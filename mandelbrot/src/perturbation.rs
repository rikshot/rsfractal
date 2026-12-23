use std::sync::{Arc, Mutex, OnceLock, PoisonError, TryLockError};

use dashu::complex::CBig;
use dashu::float::FBig;

use crate::cancel::{CANCEL_STEPS, Cancel, Cancelled, check};
use crate::fixed::HpComplex;

use crate::float::{chebyshev, cmul_flushed, flush, fma, frexp_exponent, norm_sq, pow2};
use crate::la::{Climb, LaOptions, LaTable, Linear, MIN_ROW, row_factor, size_of};
use crate::series::{Landing, Landings, Series};
use crate::shading::Track;
use crate::stripes::{Stripe, StripeSetup, StripeTable};

/// Lift an f64 pair into a complex value carrying a precision cap.
pub fn complex_from_f64(re: f64, im: f64, precision: usize) -> CBig {
    let lift = |v: f64| FBig::try_from(v).unwrap().with_precision(precision).value();
    CBig::from_parts(lift(re), lift(im))
}

/// Both parts as f64. Reads the `Repr`s directly, so this costs the same single
/// significand clone per part as `FBig::to_f64` would.
pub fn to_f64_parts(z: &CBig) -> [f64; 2] {
    [z.re().to_f64().value(), z.im().to_f64().value()]
}

/// `|z|²` in f64. Enough for every bailout test, high-precision orbits
/// included: both renderers decide escape in f32, and the f64 parts are already
/// in hand where the orbit is stored.
pub(crate) fn norm_sqr_f64([re, im]: [f64; 2]) -> f64 {
    re * re + im * im
}

/// The orbit of 0 under `z² + c` in f64 — `Z_0 = 0`, `Z_1 = c`, and so on —
/// without end: every caller stops it at the bailout or its own budget.
pub(crate) fn orbit_f64(c_re: f64, c_im: f64) -> impl Iterator<Item = [f64; 2]> {
    std::iter::successors(Some([0.0f64, 0.0]), move |&[re, im]| {
        Some([re * re - im * im + c_re, 2.0 * re * im + c_im])
    })
}

/// One reference orbit value as `(re_mantissa, re_exponent, im_mantissa,
/// im_exponent)`. f32 has the precision perturbation needs but not the range —
/// past ~1e-38 a value would fall into subnormals and then to zero, and the
/// rebase test needs it whole — so the exponent rides alongside. This is the
/// layout `perturbation.wgsl` binds.
pub type OrbitValue = [f32; 4];

fn split(v: f64) -> (f32, f32) {
    if v == 0.0 || !v.is_finite() {
        return (0.0, 0.0);
    }
    let exponent = v.abs().log2().floor() as i32;
    let mantissa = v / pow2(exponent.clamp(-1020, 1020));
    (mantissa as f32, exponent as f32)
}

/// An f64 pair as it is stored.
pub fn split_pair([re, im]: [f64; 2]) -> OrbitValue {
    let ((re_m, re_e), (im_m, im_e)) = (split(re), split(im));
    [re_m, re_e, im_m, im_e]
}

/// Reassembled as f64. Exact: an f32 mantissa and a power of two both land in
/// f64 without rounding.
pub fn unsplit(v: OrbitValue) -> [f64; 2] {
    let whole = |mantissa: f32, exponent: f32| mantissa as f64 * pow2((exponent as i32).clamp(-1020, 1020));
    [whole(v[0], v[1]), whole(v[2], v[3])]
}

#[derive(Clone, Debug)]
pub struct ReferenceOrbit {
    /// The point the orbit is of. Kept with the orbit rather than beside it, so
    /// dropping the one drops the other and nothing can name a reference whose
    /// orbit is gone.
    pub(crate) center: CBig,
    /// Shared rather than owned, so a table rebuilt for a wider view
    /// ([`Self::with_bla`]) neither copies the orbit nor makes the renderer
    /// upload it again.
    pub values: Arc<Vec<OrbitValue>>,
    /// Each value whole, as [`reference_value`] reassembles it: `Z` as both
    /// loops read it every iteration, made once here rather than there from
    /// the mantissa and exponent. The GPU binds it as it is. Shared, and
    /// rebuilt, with `values`.
    pub reference: Arc<Vec<[f32; 2]>>,
    /// The bailout the orbit was run to.
    pub(crate) bailout: f32,
    /// The `max_iterations` this orbit was computed with, so an orbit that
    /// escaped early is not recomputed for no gain.
    pub(crate) computed_max_iterations: usize,
    /// If the orbit was seen to settle onto an attracting cycle ([`CycleWatch`],
    /// or an exact repeat whose multiplier is below one) — its parameter is
    /// inside the set — how fast: the bits per iteration by which the cycle
    /// shrinks a perturbation of it.
    pub(crate) settling: Option<f64>,
    /// The table, or an empty one until [`Self::with_bla`] builds it. Shared
    /// as `values` is, so a copy of the orbit is not a copy of the table.
    pub bla: Arc<BlaTable>,
    /// [`DetailProfile`] of `values`, built the first time the steered zoom
    /// asks and shared like the values it is derived from.
    detail_profile: Arc<OnceLock<DetailProfile>>,
    /// The linear approximation table ([`crate::la`]), built the first time a
    /// loop or the weighing of the tables asks for it, and shared like the
    /// values it is built from.
    la: Arc<OnceLock<LaTable>>,
    /// Whether its rows pay in the view the orbit is for: weighed with the
    /// table, `Mandelbrot::weigh_tables`.
    pub(crate) rows_pay: bool,
    /// The last few series asked for ([`Self::series`]), and what for; and where
    /// they land.
    starts: Arc<Mutex<(Vec<Start>, Landings)>>,
    /// The last stripe table asked for, and the density and weight it is of:
    /// see [`Self::stripe_table`].
    stripes: Arc<Mutex<Option<StripesOf>>>,
    /// How the computation ended, which is what [`Self::extended`] carries on
    /// from.
    ended: Ended,
}

/// A stripe table, behind the density and the bits of the weight `α` it was
/// built for.
type StripesOf = ((u32, u32), Arc<StripeTable>);

/// What a series is worked out from beside the orbit: the view's scale, its
/// reach, and the most iterations to skip.
type StartKey = (i32, i32, usize);

/// A series asked for, or that there is none.
type Start = (StartKey, Option<Series>);

/// How a reference orbit's computation ended.
#[derive(Clone, Debug)]
enum Ended {
    /// It escaped, and has no more steps to compute whatever the budget.
    Escaped,
    /// It closed an exact cycle of this period, repeated to any budget.
    Cycled(usize),
    /// It is one period of a nucleus's orbit ([`compute_periodic_orbit`]),
    /// which serves any budget as it is: the loops rebase at its end, where it
    /// is back at zero, and carry every pixel on through the periods after.
    OnePeriod(usize),
    /// It ran its whole budget, and stopped here.
    Ran(Box<Running>),
}

/// An orbit's computation in progress: everything the next step reads.
#[derive(Clone, Debug)]
struct Running {
    c: HpComplex,
    z: HpComplex,
    /// `z` as f64: the next value to store.
    parts: [f64; 2],
    bailout: f32,
    recurrence: Recurrence<HpComplex>,
    watch: CycleWatch,
    settling: Option<f64>,
}

impl Running {
    /// The orbit of `c`, before its first step.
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

    /// Steps the orbit on from `values.len()` until it escapes or closes a
    /// cycle — filled out to `max_iterations` from the cycle — or has
    /// `max_iterations` values: how it ended, and how fast it was seen to
    /// settle. Cancelled, `values` holds part of it.
    fn run(
        mut self,
        values: &mut Vec<OrbitValue>,
        max_iterations: usize,
        cancel: Option<&Cancel>,
    ) -> Result<(Ended, Option<f64>), Cancelled> {
        for i in values.len()..max_iterations {
            if i % CANCEL_STEPS == 0 {
                check(cancel)?;
            }
            values.push(split_pair(self.parts));

            self.z.square_add(&self.c);
            self.parts = self.z.to_f64_parts();

            if escaped(norm_sqr_f64(self.parts), self.bailout) {
                values.push(split_pair(self.parts));
                return Ok((Ended::Escaped, self.settling));
            }
            self.settling = self.settling.or_else(|| self.watch.step(self.parts));
            // `z` is `Z_{i+1}`, the value the next pass would store: from here on
            // the orbit is the cycle it closes, the same values the loop would
            // have computed.
            if let Some(period) = self.recurrence.period(i + 1, &self.z) {
                let settling = self.settling.or_else(|| attracting(values, period));
                repeat_cycle(values, period, max_iterations);
                return Ok((Ended::Cycled(period), settling));
            }
        }
        let settling = self.settling;
        Ok((Ended::Ran(Box::new(self)), settling))
    }
}

impl ReferenceOrbit {
    /// The orbit of `center` whose computation ended as given, without a table
    /// yet. The one place an orbit is put together, so that what follows from
    /// `values` always does.
    fn of(
        center: &CBig,
        values: Vec<OrbitValue>,
        bailout: f32,
        (ended, settling): (Ended, Option<f64>),
        computed_max_iterations: usize,
    ) -> Self {
        Self {
            center: center.clone(),
            reference: Arc::new(values.iter().map(reference_value).collect()),
            values: Arc::new(values),
            bailout,
            computed_max_iterations,
            settling,
            bla: Arc::new(BlaTable::build(&[], 0.0)),
            detail_profile: Arc::default(),
            la: Arc::default(),
            rows_pay: false,
            starts: Arc::default(),
            stripes: Arc::default(),
            ended,
        }
    }

    /// The point the orbit is of.
    pub fn center(&self) -> &CBig {
        &self.center
    }

    /// The iteration the orbit escaped at, or the budget it was computed with
    /// if it did not.
    pub fn escape_iteration(&self) -> usize {
        match self.ended {
            // The escaped value is stored too, and is the last.
            Ended::Escaped => self.values.len() - 1,
            _ => self.computed_max_iterations,
        }
    }

    /// Whether the orbit ran its whole budget without escaping.
    pub fn never_escapes(&self) -> bool {
        self.escape_iteration() >= self.computed_max_iterations
    }

    /// Whether the orbit is long enough for `max_iterations`: one that escaped
    /// is not, though computing it again would find no more of it.
    pub(crate) fn serves(&self, max_iterations: usize) -> bool {
        matches!(self.ended, Ended::OnePeriod(_)) || self.computed_max_iterations >= max_iterations
    }

    /// Whether the loops watch each pixel for settling inside the set
    /// ([`Contraction`]): around a reference proven to settle, and fast enough
    /// that a pixel settling as it does is caught in the first half of the
    /// budget. Watching costs every pixel, and pays only where pixels stop
    /// early. Around a reference that escaped — the longest-lived of a grid
    /// across the frame — nothing settles; and beside a minibrot at 1e-60 its
    /// interior reference shrinks a perturbation by 1.2 bits a period of 81,
    /// which no pixel there gets through two windows of in 8100 iterations,
    /// so the GPU spent 12% more on the frame for nothing.
    pub fn watches_interior(&self) -> bool {
        self.settling
            .is_some_and(|rate| settles_within(rate) <= self.computed_max_iterations as f64 / 2.0)
    }

    /// The same orbit with its table rebuilt for a view whose `|δc|` reaches
    /// `max_delta`. Shares the values, and with them the GPU's copy of them.
    pub fn with_bla(&self, max_delta: f64) -> Self {
        self.with_table(BlaTable::build(&self.values, max_delta))
    }

    /// The same orbit with no table, sized for the same `|δc|`, so that a
    /// view it already serves keeps it as it is: both loops then take exact
    /// steps, and the GPU draws it through the pipeline that never looks one
    /// up.
    pub fn without_bla(&self) -> Self {
        self.with_table(BlaTable::build(&[], self.bla.max_delta))
    }

    fn with_table(&self, bla: BlaTable) -> Self {
        Self {
            bla: Arc::new(bla),
            rows_pay: false,
            ..self.clone()
        }
    }

    /// The same orbit, whose LA rows pay beside its table.
    pub(crate) fn with_rows(&self) -> Self {
        Self {
            rows_pay: true,
            ..self.clone()
        }
    }

    /// The LA table, where its rows pay in the view the orbit is for.
    pub fn paying_rows(&self) -> Option<&LaTable> {
        self.rows_pay.then(|| self.la_table())
    }

    /// How the computation ended, by name.
    #[cfg(test)]
    pub(crate) fn ended_kind(&self) -> &'static str {
        match self.ended {
            Ended::Escaped => "escaped",
            Ended::Cycled(_) => "cycled",
            Ended::OnePeriod(_) => "one period",
            Ended::Ran(_) => "ran",
        }
    }

    /// The orbit [`compute_reference_orbit`] would compute at the larger
    /// budget `max_iterations`, carried on from where this one stopped, so it
    /// costs only the steps added. An escaped orbit has none to add and one
    /// period of a nucleus needs none: each is shared as it is, its table with
    /// it. A cycle is repeated further. The steps added stop once `cancel` is
    /// set.
    pub(crate) fn extended(&self, max_iterations: usize, cancel: Option<&Cancel>) -> Result<Self, Cancelled> {
        let max_iterations = max_iterations.max(self.computed_max_iterations);
        let (values, end) = match &self.ended {
            Ended::Escaped | Ended::OnePeriod(_) => {
                return Ok(Self {
                    computed_max_iterations: max_iterations,
                    ..self.clone()
                });
            }
            Ended::Cycled(period) => {
                let mut values = Vec::with_capacity(max_iterations);
                values.extend_from_slice(&self.values);
                repeat_cycle(&mut values, *period, max_iterations);
                (values, (Ended::Cycled(*period), self.settling))
            }
            Ended::Ran(running) => {
                // Reserved as `compute_reference_orbit` reserves: the orbit
                // may yet escape at the next step.
                let added = (max_iterations + 1 - self.values.len()).min(RESERVED);
                let mut values = Vec::with_capacity(self.values.len() + added);
                values.extend_from_slice(&self.values);
                let end = Running::clone(running).run(&mut values, max_iterations, cancel)?;
                values.shrink_to_fit();
                (values, end)
            }
        };
        Ok(Self::of(&self.center, values, self.bailout, end, max_iterations))
    }

    /// The orbit's LA table ([`crate::la`]), built on first use. Not beside a
    /// short exact cycle: a reference that repeats every `p < MIN_ROW` values
    /// is inside a component of that period, whose rows pass through the
    /// cycle's every value each `p` iterations — beside `deep_interior`'s
    /// period-3 cycle each was 3 long, below what is kept, and at 2^22
    /// iterations the build took 2.2 s for no row.
    pub fn la_table(&self) -> &LaTable {
        self.la.get_or_init(|| match self.ended {
            Ended::Cycled(period) | Ended::OnePeriod(period) if period < MIN_ROW => LaTable::default(),
            _ => LaTable::build(&self.values, &LaOptions::default()),
        })
    }

    /// The head start of a view of the scale `2^k0` whose pixels have `|d|` of
    /// at most `reach`, at a budget of `max_iterations`: see [`Series`]. Worked
    /// out for the next power of two past the reach, so a zoom needs a new one
    /// only every so many frames, and kept: every subframe asks, and so do both
    /// renderers.
    pub(crate) fn series(&self, k0: i32, reach: f64, max_iterations: usize) -> Option<Series> {
        if !(f64::MIN_POSITIVE..1e6).contains(&reach) {
            return None;
        }
        let key = (k0, reach.log2().ceil() as i32, max_iterations.saturating_sub(1));
        // Where f64 holds the reach itself.
        if !(-1000..=100).contains(&(key.0 + key.1)) {
            return None;
        }
        // Never waited for: the web page's own thread asks too, which may not
        // block. Whoever finds it taken works the series out for itself, which
        // comes to the same, and it is not held while one is worked out.
        let kept = || match self.starts.try_lock() {
            Ok(kept) => Some(kept),
            Err(TryLockError::Poisoned(kept)) => Some(kept.into_inner()),
            Err(TryLockError::WouldBlock) => None,
        };
        let (k0, reach, limit) = key;
        let mut from = None;
        if let Some(kept) = kept() {
            if let Some((_, series)) = kept.0.iter().find(|(of, _)| *of == key) {
                return *series;
            }
            from = kept.1.nearest(k0 + reach, limit);
        }
        let landing = Landing::find(&self.values, k0 + reach, limit, self.bailout, from.as_ref());
        let series = landing.map(|landing| Series::at(&landing, k0, reach));
        if let Some(mut kept) = kept() {
            landing.inspect(|&landing| kept.1.keep(landing));
            if kept.0.len() >= 16 {
                kept.0.remove(0);
            }
            kept.0.push((key, series));
        }
        series
    }

    /// The orbit's stripe table for `setup`, built once and kept: a frame asks
    /// for it on both renderers, and building it walks the whole orbit. A run's
    /// skipped terms are the ones at the reference indices it passes, so how
    /// the BLA table's runs are aligned does not enter it: the stored sums are
    /// taken at whatever index a run starts from and ends one short of. Only
    /// the last is kept.
    pub(crate) fn stripe_table(&self, setup: &StripeSetup) -> Arc<StripeTable> {
        let key = (setup.density, setup.alpha.to_bits());
        // Not held while one is built, which runs on the thread pool the
        // asking render may itself be running on.
        let last = || self.stripes.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some((kept, table)) = &*last()
            && *kept == key
        {
            return table.clone();
        }
        let table = Arc::new(StripeTable::build(&self.values, setup));
        *last() = Some((key, table.clone()));
        table
    }

    /// How many iterations the view around this reference can spend usefully.
    /// See [`Derivative`].
    ///
    /// The steered zoom asks this every frame with a target that moves a little
    /// each time, so the running maximum of `log2|D|` along the orbit — which
    /// depends on the orbit alone — is built once and searched, rather than the
    /// derivative being re-run from the start each frame.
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
        // One period of a nucleus stands for the whole budget of its orbit,
        // and the derivative restarts at each return to zero, so the period
        // has seen all it reaches: it is that orbit's verdict, not that of an
        // orbit cut short after a period.
        let length = match self.ended {
            Ended::OnePeriod(_) => self.computed_max_iterations,
            _ => self.values.len(),
        };
        verdict(target, profile.reached, ending, length)
    }
}

/// Sub-pixel headroom the iteration budget is sized for. An eighth of a pixel
/// keeps the escape-time bands from crawling under a supersampled edge.
const DETAIL: f64 = 8.0;

/// `log2` of the derivative that puts a one-pixel step past the bailout, at
/// [`DETAIL`]'s sub-pixel headroom; `None` for a spacing nothing can be sized
/// against.
fn detail_target(pixel_spacing: f64, bailout: f32) -> Option<f64> {
    (pixel_spacing > 0.0 && !pixel_spacing.is_nan())
        .then(|| (bailout as f64).sqrt().log2() - (pixel_spacing / DETAIL).log2())
}

/// Decides how many iterations a view can spend before nothing it draws can
/// change, by following `D = dZ/dc` along an orbit.
///
/// A point `δ` from that orbit's parameter has `z_n ≈ Z_n + δ·D_n`, and a
/// bounded orbit keeps `Z_n` small, so that point has already escaped once
/// `|δ·D_n|` passes the bailout radius. Once that holds for a `δ` of one pixel,
/// every pixel but the centre's own has escaped and every band still to come is
/// finer than the screen — which makes this the largest iteration count the view
/// can spend and still show something new: the first `n` at which the running
/// maximum of `log2|D|` passes [`detail_target`].
///
/// No function of the zoom alone can stand in for it: at one and the same zoom a
/// dendrite needs 66 iterations and the inside of a minibrot a quarter million.
/// Nor can the deepest pixel on screen, which is unbounded — there is always a
/// pixel closer to the boundary — and says nothing about what is visible.
#[derive(Clone, Copy, Debug)]
struct Derivative {
    /// `D`, carried as `(re, im) · 2^exponent` so it can outgrow f64's range: at
    /// a zoom of 1e-300 the derivative it has to reach is of order 1e300.
    re: f64,
    im: f64,
    exponent: i32,
    /// The running maximum of `log2|D|`.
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

    /// Feeds `Z_n`, advancing `D` by `D <- 2·Z·D + 1`, and returns the running
    /// maximum of `log2|D|` — infinite once `D` has overflowed, which passes any
    /// target.
    fn step(&mut self, z: [f64; 2]) -> f64 {
        const RENORM: i32 = 512;
        // The `+ 1` is scaled into D's current exponent; once that underflows the
        // term is genuinely negligible beside D itself.
        let (re, im) = (
            2.0 * (z[0] * self.re - z[1] * self.im) + pow2_or_zero(-self.exponent),
            2.0 * (z[0] * self.im + z[1] * self.re),
        );
        self.re = re;
        self.im = im;
        let magnitude = re.hypot(im);
        if !magnitude.is_finite() {
            return f64::INFINITY;
        }
        if magnitude > 0.0 {
            self.reached = self.reached.max(magnitude.log2() + self.exponent as f64);
        }
        if magnitude > pow2_or_zero(RENORM) {
            self.re *= pow2_or_zero(-RENORM);
            self.im *= pow2_or_zero(-RENORM);
            self.exponent += RENORM;
        }
        self.reached
    }
}

/// The bound on Kantorovich's ratio [`CycleWatch`] certifies under: a
/// thirty-second of the theorem's own half, because `f^j''` is taken at one
/// point rather than bounded over the ball. At a quarter the orbits creeping
/// past the cusp at 0.25 certified as attracted from 0.25 + 1e-10 outwards; at
/// a sixteenth two escaping points of a 4000-point scatter over the boundary
/// still did; at this, none of those did, nor any of 18000 points crowded
/// around six parabolic roots.
const KANTOROVICH: f64 = 1.0 / 64.0;

/// Watches an orbit for having settled onto an attracting cycle: the one way a
/// bounded orbit can end that no iteration budget changes, because its
/// parameter is inside the set.
///
/// How large `D` has grown cannot tell this apart from an orbit that is merely
/// slow. Beside a parabolic point — the cusps and valleys a deep zoom sits in —
/// `D` grows polynomially rather than exponentially: Seahorse Valley's point
/// at -0.7436+0.1318i reaches 11 bits in 256 iterations and escapes at 3088,
/// and taking a small derivative for a settled orbit held the budget at
/// whatever it was, as low as 64, for good.
///
/// So this asks for a certificate instead. It keeps Brent's checkpoints — the
/// orbit value at each power of two — and, since the last one, the first and
/// second derivatives of `f^j` with respect to `z`. An orbit that has returned
/// close to its checkpoint has a fixed point of `f^j` nearby by Kantorovich's
/// theorem once `|Δ|·|f^j''| / |f^j' - 1|²` is small, `Δ` being the distance it
/// returned to; and if `f^j'` there is below one, that cycle is attracting and
/// the orbit lies in its basin. A slow orbit beside a parabolic point fails
/// exactly here — it returns close, but no closer than `f^j' - 1` is small —
/// as does one shadowing a minibrot it is outside of, which returns only to
/// within the minibrot's own scale, where `f^j''` is of order one over it.
#[derive(Clone, Debug)]
struct CycleWatch {
    /// The orbit value the window started at, and the last value fed in.
    saved: [f64; 2],
    last: [f64; 2],
    /// `(f^j)'` and `(f^j)''` at `saved`, for the `j` steps since.
    first: [f64; 2],
    second: [f64; 2],
    steps: usize,
    window: usize,
    /// Cleared once the derivatives grow past f64, which nothing attracting
    /// does over a single window; the next checkpoint starts them afresh.
    live: bool,
}

impl CycleWatch {
    /// Watching from `Z_0 = 0`.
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

    /// Feeds the next orbit value; once the orbit is certified to be
    /// converging onto an attracting cycle, how fast: the bits by which
    /// `(f^j)'` shrinks per iteration.
    fn step(&mut self, z: [f64; 2]) -> Option<f64> {
        if self.live {
            // (f∘g)' = 2g·g' and (f∘g)'' = 2g·g'' + 2g'², with g the j steps so far.
            let twice = [2.0 * self.last[0], 2.0 * self.last[1]];
            let square = cmul(self.first, self.first);
            let second = cmul(twice, self.second);
            self.second = [second[0] + 2.0 * square[0], second[1] + 2.0 * square[1]];
            self.first = cmul(twice, self.first);
            let size = |v: [f64; 2]| v[0] * v[0] + v[1] * v[1];
            self.live = size(self.first) < 1e200 && size(self.second) < 1e200;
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
        let delta = (z[0] - self.saved[0]).hypot(z[1] - self.saved[1]);
        let multiplier = self.first[0].hypot(self.first[1]);
        let slope = (self.first[0] - 1.0).hypot(self.first[1]);
        let curvature = self.second[0].hypot(self.second[1]);
        // Kantorovich's ratio for Newton's method on f^j(z) - z, which
        // guarantees a fixed point within 2·Δ/slope below a half — and that
        // fixed point's multiplier below one.
        let h = delta * curvature / (slope * slope);
        h <= KANTOROVICH && multiplier + 2.0 * h * slope < 1.0
    }
}

/// Steps between the checkpoints a [`DetailProfile`] keeps.
const PROFILE_BLOCK: usize = 64;

/// [`Derivative::step`]'s answers along an orbit — the running maximum of
/// `log2|D|` after each value, ending early at the first infinite one — kept
/// as a checkpoint every [`PROFILE_BLOCK`] steps rather than an f64 per step.
///
/// The answers are non-decreasing, so the block in which they first pass a
/// target is the first whose last answer does, and replaying that block from
/// its checkpoint finds the step: the same arithmetic from the same state, so
/// the same step a walk from the start would stop at. A sixteenth of the
/// memory, against at most a block's worth of steps per question — and the
/// steered zoom asks one question a frame, of an orbit up to millions long.
#[derive(Debug)]
struct DetailProfile {
    /// The derivative before each block's first step.
    starts: Vec<Derivative>,
    /// The answer after each block's last step.
    ends: Vec<f64>,
    /// The answer after the last step, or `-∞` for an empty orbit.
    reached: f64,
}

impl DetailProfile {
    fn new(values: &[OrbitValue]) -> Self {
        let blocks = values.len().div_ceil(PROFILE_BLOCK);
        let (mut starts, mut ends) = (Vec::with_capacity(blocks), Vec::with_capacity(blocks));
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
            ends.push(reached);
            if reached.is_infinite() {
                break;
            }
        }
        Self { starts, ends, reached }
    }

    /// The first step, of the orbit `values` this was built from, after which
    /// the running maximum passes `target`; `None` if it never does.
    fn first_past(&self, target: f64, values: &[OrbitValue]) -> Option<usize> {
        let block = self.ends.partition_point(|&end| end <= target);
        let mut derivative = *self.starts.get(block)?;
        let first = block * PROFILE_BLOCK;
        (first..)
            .zip(&values[first..])
            .find_map(|(n, &value)| (derivative.step(unsplit(value)) > target).then_some(n))
    }
}

/// [`ReferenceOrbit::iterations_for_detail`] for a view too shallow for
/// perturbation, where there is no stored reference to read: the orbit of `c`
/// itself, iterated in f64 up to `max_iterations`.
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

/// How an orbit that never reached its detail target ended.
#[derive(Clone, Copy, Debug)]
enum Ending {
    /// It left the set at this iteration.
    Escaped(usize),
    /// It settled onto an attracting cycle ([`CycleWatch`]).
    Attracted,
    /// It was still going when the budget ran out.
    CutShort,
}

/// Orbit length below which an attracting cycle still asks for more budget.
///
/// A cycle certified this early proves the centre interior, but the budget it
/// was certified under is too short for the frame around it: from a cap of one
/// a dump could load with, the default view held at 16 iterations, a blur,
/// for good. Past this the cycle holds the budget where it is.
const SHORTEST_HOLD: usize = 256;

/// What to conclude when an orbit of `length` values ended without its
/// derivative reaching `target`, having got as far as `reached`.
fn verdict(target: f64, reached: f64, ending: Ending, length: usize) -> DetailIterations {
    match ending {
        // It did not run out of budget, it ended, and nothing near it outlives
        // it.
        Ending::Escaped(n) => return DetailIterations::Escaped(n),
        // Inside the set, `D` converges with the orbit and never reaches the
        // target, so the view is descending into solid interior.
        Ending::Attracted if length >= SHORTEST_HOLD => return DetailIterations::Bounded,
        Ending::Attracted | Ending::CutShort => {}
    }
    // `log|D|` grows about linearly in n along a bounded orbit, so how far
    // short it fell scales into how much further it had to run. Estimating
    // that beats doubling the budget every frame until the criterion fires,
    // which overshoots by up to a factor of two and takes several frames of
    // visibly jumping numbers to get there.
    let estimate = length as f64 * (target / reached);
    DetailIterations::Truncated(if estimate.is_finite() {
        (estimate as usize).max(length + 1)
    } else {
        length * 2
    })
}

/// What [`Derivative`] could conclude about a view.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum DetailIterations {
    /// The escape-time bands fell below a pixel here, so this is the largest
    /// iteration count the view can spend and still show something new.
    Sufficient(usize),
    /// The orbit left the set before its bands got that fine. Nothing beside
    /// it outlives it, but it says nothing of the rest of the frame.
    Escaped(usize),
    /// The orbit ended while the derivative was still climbing, so the view needs
    /// more iterations than the reference was computed with. Carries an estimate
    /// of how many, extrapolated from how far the derivative got.
    Truncated(usize),
    /// The orbit settled onto an attracting cycle, so the view is heading into
    /// solid interior. No iteration count helps.
    Bounded,
}

/// `2^exponent`, saturating to zero or infinity instead of wrapping the way the
/// bit-twiddling [`pow2`] would outside its range.
fn pow2_or_zero(exponent: i32) -> f64 {
    if exponent < -1022 {
        0.0
    } else if exponent > 1023 {
        f64::INFINITY
    } else {
        pow2(exponent)
    }
}

/// The bound the radii are derived against: `δ²` is dropped where
/// `|δ|² ≤ ε·|2·Z·δ|`, so a level-0 radius is `2·ε·|Z|`.
///
/// The rounding of one f32 operation: a run drops no more than the loops' own
/// arithmetic does with every step it replaces. Measured against ground truth
/// (`tools/src/bin/ground_truth.rs`) on four flight frames from 7e-13 to
/// 3e-25, Seahorse Valley at 1e-10 and three minibrot views to 3e-298, it gets
/// no pixel wrong that `f64::EPSILON` got right — slightly fewer wrong in all,
/// since every step a run replaces is a rounding saved — while the flight's
/// frames render 15–48% faster. `f64::EPSILON`, used before, closed every run
/// above a zoom of about 1e-16.
///
/// Measured again once runs carried exponents and the table started at index
/// 1, so that runs grew to whole stretches of a minibrot's period: still the
/// loosest that costs nothing. Twice it, `2^-23`, saved 1–9% of the loop's
/// passes on four flight frames and Seahorse Valley at 1e-10, and got
/// 0.24–0.68% more of their pixels' escape counts wrong, against a spread of
/// 0.1% between equally good tables.
const EPSILON: f64 = f32::EPSILON as f64 / 2.0;

/// One bivariate linear approximation, as it is composed. Over a run of
/// reference iterations it maps `δ ↦ a·δ + b·δc`, dropping the `δ²` term of the
/// exact recurrence, and holds only while `|δ| < r` — the radius below which
/// that term stays under the rounding of the linear one. Composed in f64 and
/// stored as f32 mantissas with exponents ([`pack`]), which costs nothing at
/// render time.
#[derive(Clone, Copy, Debug)]
struct Bla {
    a: [f64; 2],
    b: [f64; 2],
    r: f64,
}

/// Zhuoran's bivariate linear approximation, in place of series approximation.
///
/// Level `l` covers `2 << l` iterations and its entry `i` starts at reference
/// index `1 + (i << (l + 1))`, so a run can only begin one past a multiple of
/// its stride. Levels are built by merging adjacent pairs, which keeps the
/// whole table under `n` entries.
///
/// The table starts at index 1, as mathr's, Fraktaler 3's and FractalShark's
/// do, because index 0 is `Z_0 = 0`, whose step has a radius of zero: aligned
/// there, the first entry of every level was closed, and a pixel starting out
/// or rebasing to `m = 0` climbed back through runs of 2, 4, 8, … before it
/// could take a long one. From index 1 it takes one exact step and then the
/// longest run that holds.
///
/// The single-iteration runs everything is merged from are not stored. A run
/// of one costs what the exact step costs and drops a term, so neither loop
/// would take one; and merging never widens a radius, so wherever a run of two
/// applies, the single step it starts with would have too. Testing that step
/// first, as storing it would mean, could never change the answer.
///
/// Unlike a series — one skip from iteration zero, fitted to the whole view, so
/// bounded by the worst pixel in it — these runs start anywhere in the orbit and
/// are picked per pixel, and they keep applying after a rebase.
#[derive(Clone, Debug)]
pub struct BlaTable {
    /// `(a_re, a_im, b_re, b_im)` per entry, levels back to back, in the layout
    /// the shader binds: mantissas, over the power of two in the entry's word
    /// of `radii`.
    coefficients: Vec<[f32; 4]>,
    /// Each entry's radius and its coefficients' exponent, in one word
    /// ([`pack`]); zero for a run that never applies.
    radii: Vec<u32>,
    /// Entries in level 0, the runs of two. Every level above holds half of the
    /// one below, so this and `levels` walk the whole table — no offset array,
    /// and the CPU and the shader index it the same way.
    level0: usize,
    levels: usize,
    /// Whether any run is stored over an exponent other than zero: the GPU
    /// draws a table without one through a pipeline that never reads it.
    scaled: bool,
    /// The `|δc|` bound the radii were derived against.
    pub(crate) max_delta: f64,
}

/// `bla` as both loops can use it: with its radius closed when it or the
/// coefficients pass what [`pack`] stores — a radius below f64's normal range,
/// a largest coefficient outside `[2^-1022, 2^1023)` or not finite. f64 bounds
/// the table, not f32: the coefficients are stored with exponents and the loops
/// fold those into their scale. Applied before a run is merged, so every run
/// built from an unusable one is unusable too and merging still never widens a
/// radius.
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

/// `floor(log2 v)` for a positive normal f64, from its bits.
pub(crate) fn exponent_f64(v: f64) -> i32 {
    ((v.to_bits() >> 52) & 0x7FF) as i32 - 1023
}

/// How far from one a run's largest coefficient can be and still be stored
/// and applied as it is: both loops apply a run to a correction kept within
/// 1e6 of one, and then square the result to test it, which past this could
/// leave f32's range.
const PLAIN: f64 = (1u64 << 40) as f64;

/// Bits of a radius's mantissa a run's word keeps, below the leading one.
pub(crate) const RADIUS_BITS: u32 = 10;

/// Where a word's coefficient exponent starts, and the bias it is stored with.
const EXPONENT_SHIFT: u32 = RADIUS_BITS;
const EXPONENT_BIAS: i32 = 1024;

/// Where a word's radius exponent starts: the top eleven bits, holding `-e`
/// for a radius of `1.f·2^e`.
pub(crate) const RADIUS_EXPONENT_SHIFT: u32 = 21;

/// A run as the loops read it: its coefficients over `2^e`, and one word
/// holding `e` and the radius — the radius's exponent in the top eleven bits,
/// `e` in the next eleven, and the radius's mantissa, cut to [`RADIUS_BITS`],
/// in the rest.
///
/// f32 holds neither as they are. Past a zoom of about 1e-12 a long run's
/// coefficients pass anything f32 can apply — beside the minibrot at 3e-298,
/// a cap on them at 1e12 stopped every run at 32 of its period's 396
/// iterations — and a run whose path passes near zero has a radius below
/// f32's range. So the loops apply `a·w + b·d` to the
/// stored coefficients, which is the run's result over `2^e`, and add `e` to
/// the scale the correction is carried at: exact, as scaling by a power of two
/// is. `e` brings the largest coefficient into `[1, 2)`; a coefficient `2^-126`
/// or more smaller than it is zero, its term past f32's rounding of the other
/// one's.
///
/// Except where f32 can apply the run as it is: coefficients within
/// [`PLAIN`] of one are stored whole, over `e = 0`, as all of a shallow view's
/// are. Changing the scale costs both loops three `ldexp`, and on the GPU a
/// run taken by one pixel holds up its neighbours while they wait for it, so
/// it is done only where the run needs it.
///
/// The radius is only a threshold, so it keeps eleven bits of mantissa,
/// truncated: rounding down never widens it, and cutting every radius alike
/// leaves the lookup's order intact — a merged run's radius is still no wider
/// than its first half's. Radii at or above one (an orbit value past 2^23,
/// which only a bailout past 2^46 stores) are kept just under it. A word of zero is a closed run, as no radius below
/// one encodes to it.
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

/// The exponent a run's coefficients are stored over, from its word.
pub(crate) fn coefficient_exponent(word: u32) -> i32 {
    ((word >> EXPONENT_SHIFT) & 0x7FF) as i32 - EXPONENT_BIAS
}

pub(crate) fn cmul(p: [f64; 2], q: [f64; 2]) -> [f64; 2] {
    [p[0] * q[0] - p[1] * q[1], p[0] * q[1] + p[1] * q[0]]
}

/// Compose two runs, `x` then `y`, with `y` starting where `x` ends:
/// `δ'' = a_y·(a_x·δ + b_x·δc) + b_y·δc`. The composite is valid only where both
/// halves are, so `y`'s radius is pulled back through `x`.
fn merge(x: &Bla, y: &Bla, max_delta: f64) -> Bla {
    let a_x = x.a[0].hypot(x.a[1]);
    let b_x = x.b[0].hypot(x.b[1]);
    let pulled = if a_x > 0.0 {
        ((y.r - b_x * max_delta) / a_x).max(0.0)
    } else if b_x * max_delta < y.r {
        // `x` maps every δ to `b_x·δc`, which `y` takes whatever δ was.
        f64::INFINITY
    } else {
        // Nor does it take that: `a_x` is exactly zero where a long product
        // along an attracting cycle underflowed, and `y` may be closed.
        0.0
    };
    let ab = cmul(y.a, x.b);
    Bla {
        a: cmul(y.a, x.a),
        b: [ab[0] + y.b[0], ab[1] + y.b[1]],
        r: x.r.min(pulled),
    }
}

/// A run that never applies, to fill the build's buffers before they are
/// written.
const CLOSED: Bla = Bla {
    a: [0.0; 2],
    b: [0.0; 2],
    r: 0.0,
};

impl BlaTable {
    /// Built in one pass along the orbit, a block at a time, so the f64 runs
    /// in flight are a block's and one per level above it. Built a whole level
    /// at a time, they were two levels' worth, 60 bytes per orbit entry: three
    /// times the finished table, and the process's peak at a deep budget.
    ///
    /// Every entry is the same merge of the same two halves either way, so
    /// the table is too. A closed run is left as the zeroed allocation has it,
    /// so the pages of a level that died are never touched; the levels from
    /// the first dead one up are cut off at the end.
    pub(crate) fn build(values: &[OrbitValue], max_delta: f64) -> Self {
        // The steps the table is made of, from index 1 on: a single step maps
        // index `i` to `i + 1`, so the last value has no run of its own.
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

        // Each level holds half the one below; an odd trailing entry has no
        // partner and simply stops there.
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
        // `runs` into `level` from its entry `index` on.
        let mut put = |level: usize, index: usize, runs: &[Bla]| {
            let at = offsets[level] + index..offsets[level] + index + runs.len();
            for ((coefficients, radius), run) in coefficients[at.clone()].iter_mut().zip(&mut radii[at]).zip(runs) {
                // A closed run is never applied, so its coefficients are not
                // kept: they may be the ones f64 could not hold.
                if run.r > 0.0 {
                    open[level] = true;
                    (*coefficients, *radius) = pack(run);
                    scaled |= coefficient_exponent(*radius) != 0;
                }
            }
        };

        // A block's runs of two are merged up a level at a time in buffers
        // that stay in cache. The run that tops a full block carries on up the
        // way a binary counter carries, waiting at its level until its partner
        // arrives. A last, partial block has nothing above its own levels: the
        // runs it lacks are the trailing ones.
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

        // Once the pull-back has closed every radius a level is dead, and so
        // is every level above it. A table that dies at its first level is
        // empty, which is the usual case above a zoom of ~1e-8.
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

    /// The longest run available from reference index `m` for a scaled
    /// correction of `w_norm_sq = |w|²`, capped at `max_stride`: its length,
    /// its coefficients and the exponent they are stored over.
    #[inline(always)]
    fn lookup(&self, m: usize, w_norm_sq: f32, k: i32, max_stride: usize) -> Option<(usize, [f32; 4], i32)> {
        let (stride, entry) = self.find(m, w_norm_sq, k, max_stride)?;
        Some((
            stride,
            self.coefficients[entry],
            coefficient_exponent(self.radii[entry]),
        ))
    }

    /// [`Self::lookup`]'s run as its length and its entry, read only once
    /// the search is over: a run found on the way up is no use once a longer
    /// one is. Merging only ever shrinks a radius, so the first level that
    /// fails ends the search. This is `bla_lookup` in `perturbation.wgsl`,
    /// step for step.
    ///
    /// Inlined by hand, as [`rescaled_step`] is: with a second copy of the
    /// loop to serve, the shaded one, LLVM stopped inlining either into the
    /// plain one, which cost deep frames 8–14%.
    #[inline(always)]
    fn find(&self, m: usize, w_norm_sq: f32, k: i32, max_stride: usize) -> Option<(usize, usize)> {
        let mut found = None;
        let mut offset = 0;
        let mut count = self.level0;
        // Every run starts one past a multiple of its stride; at index 0 none.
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
            // The stored radius bounds |δ| = |S·w|, and the loop carries w, so
            // bring it into the same units. Its square is flushed as the GPU
            // flushes it, so that a w of zero is refused on both.
            let word = self.radii[offset + index];
            let r = scaled_radius(word, k);
            if w_norm_sq >= flush(r * r) {
                break;
            }
            found = Some((stride, offset + index));
            offset += count;
            count /= 2;
        }
        found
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

    /// Whether any run's coefficients are stored over an exponent, which a
    /// loop applying the table has to fold into its scale.
    pub fn scaled(&self) -> bool {
        self.scaled
    }
}

/// The initial `k` of the scaled correction `δ = S·w`, `S = 2^k`, for a view
/// whose `|δc|` reaches `extent`: taken from the view's size so the loop starts
/// with a `δc/S` of order one, clear of f32's exponent floor — `δc` itself is
/// subnormal below ~1e-38, zero below ~1e-45.
pub(crate) fn scale_exponent_for(extent: f64) -> i32 {
    if extent > 0.0 { extent.log2().floor() as i32 } else { 0 }
}

/// `ldexp`, clamped exactly as `perturbation.wgsl` clamps it: WGSL leaves a
/// large exponent indeterminate, and the callers want saturation rather than an
/// infinity. The ceiling keeps a saturated value's square finite. A subnormal
/// result is flushed, as the GPU's `ldexp` flushes it.
pub(crate) fn scale_by(v: f32, exponent: i32) -> f32 {
    flush((v as f64 * pow2(exponent.clamp(-149, 60))) as f32)
}

/// [`scale_by`] for a stored orbit value, `mantissa·2^exponent` with
/// `|mantissa|` in `[1, 2]` as [`split`] leaves it. Above an exponent of -127
/// that is always normal and below it always subnormal, so only the one
/// exponent between needs [`flush`]'s test, which cost a sixth of a render at
/// 1e-10 when the loop still scaled four of these an iteration.
#[inline(always)]
fn scale_mantissa(mantissa: f32, exponent: i32) -> f32 {
    if exponent > -127 {
        (mantissa as f64 * pow2(exponent.min(60))) as f32
    } else if exponent == -127 {
        // Just under 2 it rounds up to the smallest normal, and stays.
        flush((mantissa as f64 * pow2(-127)) as f32)
    } else {
        0.0
    }
}

/// `Z` itself from a stored value, as the perturbation loops read it every
/// iteration. `|Z|` is bounded by the bailout, so its exponent needs no
/// ceiling; a value below f32's range is zero here, and the step that would
/// need it goes through [`rescaled_step`]. Made once per orbit, into
/// [`ReferenceOrbit::reference`], which both loops read: reassembling two
/// parts every iteration was eight of the CPU loop's floating-point
/// operations.
pub fn reference_value(value: &OrbitValue) -> [f32; 2] {
    [
        scale_mantissa(value[0], value[1] as i32),
        scale_mantissa(value[2], value[3] as i32),
    ]
}

/// `Z/S` from a stored value, for `S = 2^k`. It only matters where it is of
/// order one — the only place a rebase can fire — so saturating further out
/// gives the same answer. `reference_over_scale` in `perturbation.wgsl`.
fn reference_over_scale(value: &OrbitValue, k: i32) -> [f32; 2] {
    [
        scale_mantissa(value[0], value[1] as i32 - k),
        scale_mantissa(value[2], value[3] as i32 - k),
    ]
}

/// `v` itself, in a register of its own, for every write to the loops' `w`.
/// Left to itself LLVM's SLP vectorizer packs `w`'s two parts into one
/// two-lane register, and the lane shuffles an exact step then needs sit on
/// the chain each pass waits on the last through: about 15 cycles a step
/// where scalar code takes 12, and 16–22% more time on views drawn mostly by
/// exact steps. An empty `asm!` hides a value from the vectorizer and emits
/// nothing. It has to take every write: a merge of `w` that one of them
/// reaches unhidden is packed again, and the shuffles move there. Rust has no
/// per-function switch for the pass, and switching it off for the build
/// slows the direct loop, which it helps. `tools/loop_lanes.sh` counts the
/// shuffles left in a build.
#[inline(always)]
fn unpaired(v: f32) -> f32 {
    #[cfg(target_arch = "aarch64")]
    {
        let mut v = v;
        // SAFETY: the template is a comment, so the block executes nothing:
        // it leaves the register it is given, and everything else, as it was.
        unsafe { core::arch::asm!("/* {0:s} */", inout(vreg) v, options(pure, nomem, nostack, preserves_flags)) };
        v
    }
    #[cfg(not(target_arch = "aarch64"))]
    v
}

/// Whether the rebase test, `|Z/S + w|² < |w|²`, could pass, from the
/// exponents of `z_sq = |Z|²` and `w_sq = |w|²` alone: `false` only where
/// `|Z/S|` is over four times `|w|` — `|Z|²` at least `2^6` times
/// `|w|²·S²`, which leaves a power of two to spare for the rounding of both
/// squares — so `Z/S + w` cannot be the shorter. Inconclusive where `|Z|²` is
/// zero or subnormal, since `Z/S` can still be of order one there, and where
/// `|w|²` reaches `2^112`, near the top of f32's range, which only a long run
/// leaves and [`rebase_test`] takes on a scale of its own.
/// The test it gates takes two scalings that are most of its cost, and is
/// skipped on nearly every iteration. `may_rebase` in `perturbation.wgsl`.
#[inline(always)]
fn may_rebase(z_sq: f32, w_sq: f32, k: i32) -> bool {
    let ez = (z_sq.to_bits() >> 23) as i32 - 127;
    let ew = (w_sq.to_bits() >> 23) as i32 - 127;
    ez == -127 || ew >= 112 || ez - 2 * k < ew + 6
}

/// How many powers of two the rebase test, `|Z/S + w|² < |w|²`, takes both
/// sides down by: zero unless `|w|²` reaches `2^101`, and then enough to bring
/// it under that. `Z/S` saturates at `2^60` ([`reference_over_scale`]), which
/// is harmless only while `|w|` is well under it — a saturated `Z/S` is then
/// still larger than `2·|w|`, as the real one is, and the test fails as it
/// should. But a run of the table can leave `w` past `2^59` before the
/// rescale at the foot of the loop brings it back, and there a saturated `Z/S`
/// could cancel it: the test passed where `|Z/S|` was `2^139` times `|w|`, the
/// pixel was rebased onto a `z` near zero that it was nowhere near, and beside
/// the minibrot at 1e-60 one pixel in 350 that escapes was drawn inside.
/// Scaling by a power of two is exact, so where nothing saturates the answer,
/// and the `w` a rebase leaves, are the ones the unscaled test gives.
/// `rebase_shift` in `perturbation.wgsl`.
#[inline(always)]
fn rebase_shift(w_sq: f32) -> i32 {
    (((w_sq.to_bits() >> 23) as i32 - 127 - 100).max(0)) >> 1
}

/// The rebase test for `w` at the reference value `value`, `w_sq = |w|²`:
/// whether `|Z/S + w| < |w|`, and `Z/S + w`, the `w` a rebase leaves, with its
/// `|·|²`.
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

/// [`rebase_test`] with both sides taken down by `shift`, and the sum brought
/// back up: off the path the test takes on nearly every pass, where these
/// four `ldexp` cost views from 1e-10 to 1e-100 1–9% of their time.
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

/// Whether `w_sq = |w|²` has drifted far enough from one for the loops to
/// rescale `w`: past 1e12, or under 1e-12 but normal — a subnormal `|w|²` is
/// zero to the GPU, which then leaves `w` alone, and so does this. That is
/// `w_sq > 1e12 || (f32::MIN_POSITIVE..1e-12).contains(&w_sq)`, compared as
/// bits, which order as the values do for every `f32` from zero up and put
/// NaN above infinity: two integer range tests on the bits `may_rebase`
/// already took, in place of three floating-point comparisons and the
/// constants they load on every pass.
#[inline(always)]
fn needs_rescale(w_sq: f32) -> bool {
    const LOW: u32 = f32::MIN_POSITIVE.to_bits();
    const SMALL: u32 = 1e-12f32.to_bits();
    const LARGE: u32 = 1e12f32.to_bits();
    const INFINITY: u32 = f32::INFINITY.to_bits();
    let bits = w_sq.to_bits();
    bits.wrapping_sub(LOW) < SMALL - LOW || bits.wrapping_sub(LARGE + 1) < INFINITY - LARGE
}

/// How far below the scale a pixel starts at the loops follow it with `d`
/// rescaled by [`scale_by`], whose ceiling this is: past it `d` would
/// saturate.
const DELTA_C_CEILING: i32 = 60;

/// What [`TINY`] becomes while `d` is out of range: f32's largest, which
/// every result short of an overflow is below, so every pass is redone by
/// [`rescaled_step`]. Not infinity, which the shader cannot write.
const OUT_OF_RANGE: f32 = f32::MAX;

/// Below this, in [`chebyshev`] norm, a step's result is redone by
/// [`rescaled_step`]: past it a term f32 had to drop for range — `S·w²` once
/// `S` is below f32's normal range, `2·Z·w` once `Z` is, `d` once it is — could
/// be as large as the result's own rounding.
const TINY: f32 = 1.0 / (1u64 << 56) as f32;

/// Whether one scale `S = 2^(k/2)` holds all a pixel's loop computes inside
/// f32's normal range, for a view whose own is `2^k` and a table with no run
/// over an exponent: the GPU then draws it with the scale compiled in. The
/// least is the square of a correction the size of a pixel's `δc`, `2^k` less
/// the dozen bits a pixel is of the view, over `S²`; the greatest that of one
/// as large as the reference's last value, which is past the bailout by a
/// step, and so about its `|z|²`.
pub fn fixed_scale(scale_exponent: i32, bailout: f32) -> bool {
    scale_exponent >= -90 && 2.0 * (bailout.log2() + 1.0) - scale_exponent as f32 <= 126.0
}

/// The scale a correction is pinned to, in the views [`fixed_scale`] does not
/// serve, once it has outgrown the table: `|δ|` of [`PIN_BITS`] or more. No
/// run's radius is past `2^-23·|Z|`, so nearly none applies there, and what is
/// left of the pixel, most of it on a deep flight's frames, is exact steps up
/// to the escape. Both loops then take them alone, looking nothing up and
/// moving no scale, which is what lets the GPU draw them as fast as a shallow
/// view's. `2^-24` keeps every square in f32's range from where a correction is
/// pinned to the bailout's own, up to [`PINNED_BAILOUT`].
const PINNED: i32 = -24;
const PIN_BITS: i32 = -22;

/// The largest bailout corrections are pinned under: `2^38`.
const PINNED_BAILOUT: f32 = (1u64 << 38) as f32;

/// What [`TINY`] is while the scale is pinned: a step that leaves `|δ|` under
/// `2^-24` is redone by [`rescaled_step`], on a scale of its own, since a `δc`
/// too small for the pinned one could matter to it; and the pin is gone.
const PINNED_LEAST: f32 = 1.0;

/// Whether a correction of `w_sq = |w|²` on the scale `2^k` is to be pinned.
#[inline(always)]
fn outgrown(w_sq: f32, k: i32) -> bool {
    (w_sq.to_bits() >> 23) as i32 - 127 + 2 * k >= 2 * PIN_BITS
}

/// One exact step, `δ' = 2·Z·δ + δ² + δc`, with every term carried as an f32
/// mantissa and an exponent, and the result put on a scale of its own.
///
/// The scaled loop represents each term in units of `S`, and a step that
/// shrinks `δ` by more than f32's range — the orbit passing so close to zero
/// that `Z` itself, or `S`, or `δc/S`, is below 1e-38 — leaves it nothing to
/// add up: the pixel collapsed onto the reference, and beside a minibrot at
/// 1e-60 half the frame drew black. This is Pauldelbrot's full iteration for
/// rescaled perturbation, rare enough to cost nothing. `rescaled_step` in
/// `perturbation.wgsl` is the same arithmetic. Returns the new `w` and `k`.
#[inline(always)]
fn rescaled_step(z: OrbitValue, w: [f32; 2], k: i32, d0: [f32; 2], k0: i32) -> ([f32; 2], i32) {
    let [linear, square] = step_terms(&z, w, k);
    // Every term zero is the pixel at the reference itself, which keeps its
    // scale.
    let (w, k) = rescaled_sum([linear, square, (d0, k0)], k);
    ([unpaired(w[0]), unpaired(w[1])], k)
}

/// A step's two terms in the correction `δ = w·2^k` at the stored `Z`,
/// `2·Z·δ` and `δ²`, each as a value and the exponent it is to be scaled by.
#[inline(always)]
pub(crate) fn step_terms(z: &OrbitValue, w: [f32; 2], k: i32) -> [([f32; 2], i32); 2] {
    // Z with one exponent for both parts: the larger, a part that is zero
    // having none.
    let exponent_of = |mantissa: f32, exponent: f32| {
        if mantissa == 0.0 { i32::MIN / 2 } else { exponent as i32 }
    };
    let (e_re, e_im) = (exponent_of(z[0], z[1]), exponent_of(z[2], z[3]));
    let e_z = e_re.max(e_im);
    let zm = [scale_by(z[0], e_re - e_z), scale_by(z[2], e_im - e_z)];
    let linear = [
        flush(2.0 * fma(zm[0], w[0], -flush(zm[1] * w[1]))),
        flush(2.0 * fma(zm[0], w[1], flush(zm[1] * w[0]))),
    ];
    let square = [flush(flush(w[0] - w[1]) * flush(w[0] + w[1])), flush(2.0 * w[0] * w[1])];
    [(linear, e_z + k), (square, 2 * k)]
}

/// Terms `v·2^e` summed on the largest one's scale as a value and that scale,
/// or `fallback` where every term is zero.
#[inline(always)]
pub(crate) fn rescaled_sum<const N: usize>(terms: [([f32; 2], i32); N], fallback: i32) -> ([f32; 2], i32) {
    let scale = terms
        .iter()
        .filter_map(|&(v, e)| {
            let largest = chebyshev(v[0], v[1]);
            (largest > 0.0).then(|| frexp_exponent(largest) + e)
        })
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

/// `2·z` for a `z = Z + S·w` too small for f32 — what the next step of the
/// interior watch's `∂z/∂z₁`, or of the shading's `∂z/∂c`, multiplies by — as a
/// value and a scale of its own: the larger of `Z`'s and `S·w`'s, so that
/// neither term is cut off. `Z/S` saturates at `2^60`, and just after a long
/// run `w` can be `2^58` and not yet renormalised: beside a minibrot at
/// 3e-298, where `Z` passes as close to zero as the pixel does, that cut the
/// real part of `z` in half and the distance estimates by 30%. `twice_scaled` in
/// `perturbation.wgsl`.
fn twice_scaled(z: OrbitValue, w: [f32; 2], k: i32) -> ([f32; 2], i32) {
    // Each part's frexp exponent, a part that is zero having none.
    let exponent_of = |mantissa: f32, exponent: f32| {
        if mantissa == 0.0 {
            i32::MIN / 2
        } else {
            exponent as i32 + 1
        }
    };
    let e_w = frexp_exponent(chebyshev(w[0], w[1])) + k;
    let scale = exponent_of(z[0], z[1]).max(exponent_of(z[2], z[3])).max(e_w);
    let part = |mantissa: f32, exponent: f32, w: f32| {
        flush(scale_mantissa(mantissa, exponent as i32 - scale) + scale_by(w, k - scale))
    };
    (
        [flush(2.0 * part(z[0], z[1], w[0])), flush(2.0 * part(z[2], z[3], w[1]))],
        scale,
    )
}

/// Bits the peak of `|∂z/∂z₁|` has to fall by from one window to the next, two
/// windows running, before [`Contraction`] calls a pixel inside.
pub(crate) const CONTRACTION_BITS: i32 = 16;

/// The first `n` [`Contraction`] measures at; each window after is twice the
/// one before, so the test costs a comparison per pass.
pub(crate) const CONTRACTION_START: usize = 128;

/// [`Contraction`]'s `log2|v|` for a derivative of exactly zero.
pub(crate) const NO_PEAK: i32 = i32::MIN / 4;

/// About the iterations [`Contraction`] takes to settle a pixel whose
/// derivative shrinks by `rate` bits an iteration: two windows running each
/// lose [`CONTRACTION_BITS`], the first a quarter of the way to the checkpoint
/// that notices, and the checkpoints double, so up to twice that — and never
/// before the third checkpoint.
fn settles_within(rate: f64) -> f64 {
    ((8 * CONTRACTION_BITS) as f64 / rate).max((4 * CONTRACTION_START) as f64)
}

/// Watches a pixel's `∂z/∂z₁` for the sustained contraction only an attracting
/// cycle gives, so a pixel inside the set can stop long before the budget.
///
/// A small derivative alone is not enough. An orbit passing close to zero
/// shrinks it by any factor in a step — beside a minibrot at 1e-60, by 2^100
/// once a period, before the rest of the period grows it back — and one
/// creeping past a parabolic point, a cusp or a bulb's root, shrinks it like
/// `n⁻²` for as long as it creeps, though both go on to escape. So this follows
/// the derivative's peak over windows that double in length, which once they
/// are longer than a period no longer sees the dips: an orbit settling onto an
/// attracting cycle lowers the peak by the multiplier every period, which
/// compounds over a window, and nothing that escapes lowers it twice running by
/// [`CONTRACTION_BITS`]. The derivative carries an exponent of its own: on the
/// way to a deep minibrot it grows past f32's range before it shrinks. The
/// `watching` half of `perturbation.wgsl`'s loop does the same, step for step.
struct Contraction {
    v: [f32; 2],
    exponent: i32,
    next: usize,
    /// `log2|v|`, to the bit, and the highest it reached in the current window
    /// and in the two before.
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
            // Nothing passes before there are two windows to compare with.
            last: [NO_PEAK; 2],
        }
    }

    /// From iteration `n` on, where a frame's head start lands: the derivative
    /// is then that from there, whose first window is the one `n` is in.
    fn from(n: usize) -> Self {
        Self {
            next: CONTRACTION_START.max((n + 1).next_power_of_two()),
            ..Self::new()
        }
    }

    /// Multiplies in one pass's factor, `f·2^e`: a step's `2·z` or a run's `a`.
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

    /// Whether, `n` iterations in, the pixel has been seen to settle.
    fn settled(&mut self, n: usize) -> bool {
        if n < self.next {
            return false;
        }
        self.next *= 2;
        // A derivative of exactly zero passed through zero itself, which only
        // the cycle of a nucleus does.
        let settled = self.log == NO_PEAK
            || (self.peak < self.last[0] - CONTRACTION_BITS && self.last[0] < self.last[1] - CONTRACTION_BITS);
        self.last = [self.peak, self.last[0]];
        self.peak = self.log;
        settled
    }
}

/// A run's radius in scaled units, `r/S`, from its word ([`pack`]). Unlike
/// [`scale_by`] this saturates the *value*, not the exponent: at depth `-k`
/// runs to hundreds, and clamping it would shrink every radius by many orders.
/// A radius past anything `w` can reach just means the run always applies.
/// Below f32's normal range it is zero, where its square already was. Built
/// from the word's fields alone, as `scaled_radius` in `perturbation.wgsl`
/// builds it.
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

/// Whether a high-precision orbit at `|z|² = norm_sq` has left the set. Past
/// f64's range too, whatever the bailout says: an infinite or NaN bailout
/// would otherwise keep squaring a value that has escaped until its exponent
/// overflows, which the arithmetic panics on.
fn escaped(norm_sq: f64, bailout: f32) -> bool {
    norm_sq > bailout as f64 || !norm_sq.is_finite()
}

/// HP orbit test — returns the iteration at which escape occurs (or max_iterations if none).
/// Slower than f64 but works at any zoom depth.
pub fn test_orbit_hp(c: &CBig, max_iterations: usize, bailout: f32) -> usize {
    test_orbit_hp_cancellable(c, max_iterations, bailout, None).expect("nothing cancels it")
}

/// [`test_orbit_hp`], given up once `cancel` is set: a search's test is up
/// to a whole budget of high-precision steps.
pub(crate) fn test_orbit_hp_cancellable(
    c: &CBig,
    max_iterations: usize,
    bailout: f32,
    cancel: Option<&Cancel>,
) -> Result<usize, Cancelled> {
    let c = HpComplex::new(c, bailout);
    let mut z = c.zero();
    let mut recurrence = Recurrence::new(&z);
    for i in 0..max_iterations {
        if i % CANCEL_STEPS == 0 {
            check(cancel)?;
        }
        z.square_add(&c);
        if escaped(norm_sqr_f64(z.to_f64_parts()), bailout) {
            return Ok(i + 1);
        }
        if recurrence.period(i + 1, &z).is_some() {
            return Ok(max_iterations);
        }
    }
    Ok(max_iterations)
}

/// Brent's cycle detection over the exact values of a high-precision orbit.
///
/// Iterating at a fixed precision is a deterministic map on a finite set of
/// values, so an orbit that never escapes ends up cycling exactly: around an
/// attracting cycle, once rounding is all that is left of the approach. From
/// the first value that repeats one before it bit for bit, every later value
/// repeats too, and nothing in the cycle escaped. So a reference inside the set
/// — which a search stops at, and a view inside a minibrot always gets — need
/// not run its whole budget in high precision: at the panel's cap of 2^22,
/// `deep_interior`'s reference took 1.0 s, against 0.05 s now.
///
/// Values are compared exactly. Fixed point has a single zero; dashu, where
/// it stands in, compares ignoring a zero's sign, which the iteration carries
/// no further: a part that is zero squares to zero and is stored as `+0.0`
/// either way.
#[derive(Clone, Debug)]
pub(crate) struct Recurrence<T> {
    saved: T,
    saved_at: usize,
    span: usize,
}

impl<T: Clone + PartialEq> Recurrence<T> {
    /// Watching from `z_0`.
    pub(crate) fn new(z0: &T) -> Self {
        Self {
            saved: z0.clone(),
            saved_at: 0,
            span: 1,
        }
    }

    /// Feeds `z_n`, in order: the period once `z_n` repeats an earlier value.
    /// Brent's doubling spans find a cycle of period `p` entered at `μ` within
    /// about `2·max(μ, p) + p` values, comparing each against one saved value.
    pub(crate) fn period(&mut self, n: usize, z: &T) -> Option<usize> {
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

/// How fast the cycle `values` close over their last `period` values
/// attracts, in bits per iteration, if it does: whether `2·Z` multiplied
/// around it, the cycle's multiplier, is below one. An orbit that repeats
/// exactly at a fixed precision has either settled onto an attracting cycle,
/// which [`CycleWatch`] may not yet have certified, or been stuck by rounding
/// beside a parabolic one, whose multiplier is one.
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

/// Extends an orbit to `length` values by repeating its last `period`, which
/// [`Recurrence`] has found it doing exactly.
fn repeat_cycle(values: &mut Vec<OrbitValue>, period: usize, length: usize) {
    while values.len() < length {
        values.push(values[values.len() - period]);
    }
}

/// Quick f64 orbit test — returns the iteration at which escape occurs (or max_iterations if none).
pub(crate) fn test_orbit_f64(c_re: f64, c_im: f64, max_iterations: usize, bailout: f64) -> usize {
    orbit_f64(c_re, c_im)
        .take(max_iterations)
        .position(|z| norm_sqr_f64(z) > bailout)
        .unwrap_or(max_iterations)
}

/// Whether a view of half-extents `zoom` centred on `center` is too deep for the
/// direct f32 path, which gives each pixel its own f32 `c`.
///
/// That holds up while adjacent pixels' `c` stay a margin apart in f32 — while
/// the pixel spacing stays some ulps of the largest coordinate a pixel has. The
/// ulp doubles with each power of two in |c|, so the threshold scales with it: a
/// fixed spacing left columns coinciding near |Re c| = 1.75, whose ulp of 1.19e-7
/// is wider than the 1e-7 the path used to switch at. The margin is the one 1e-7
/// leaves below |c| = 1, and 1e-7 stays the threshold there. The coordinate is
/// the centre's plus the view's reach, whatever the rotation: a 640 × 360 view
/// centred just below Im c = 1, by the dendrite at c = i, has the coarser ulp
/// above it, where 26 of its rows coincided with their neighbours.
///
/// The direct path is kept this long for its cost, not its accuracy. Against
/// high-precision escape counts (`tools/src/bin/accuracy.rs`), perturbation is
/// the more accurate at every depth below about 0.1, its rounding being
/// relative to a pixel's offset from the reference rather than to |c|: in
/// Seahorse Valley at 640 wide the direct path gets 7% of the colours wrong by
/// more than 16/255 at a zoom of 1e-2, 15% at 1e-4 and 27% at the switch,
/// perturbation 3-5% throughout; at a zoom of 2 they tie at 0.23%. Those
/// errors are where the escape count is chaotic at the pixel scale, noise for
/// noise, but for a few dozen pixels of a minibrot's outline near the switch;
/// where the truth is smooth both are right. Perturbation costs about 4x as
/// much per frame from 1e-3 to the switch, on the CPU and the GPU alike, 5-27x
/// at 1e-2, 10-14x at a zoom of 2, and 8-1300x on views mostly inside the set,
/// which the direct path settles by the cardioid and bulb test and by exact
/// cycles, and perturbation only by [`Contraction`], if at all.
pub(crate) fn needs_perturbation(zoom: (f64, f64), width: usize, center: [f64; 2]) -> bool {
    /// 1e-7 over the f32 ulp of [0.5, 1).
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

/// The precision a reference orbit is computed at for a view of half-width
/// `zoom_x`: enough for its place, and f64's and a little more below it.
pub fn required_precision_bits(zoom_x: f64) -> usize {
    let log2_zoom = -(zoom_x.ln() / std::f64::consts::LN_2);
    (log2_zoom.max(0.0) as usize).saturating_add(64)
}

/// How many of an orbit's values are reserved before it is computed: up to a
/// point, not the whole budget. Most references escape long before it, and a
/// budget typed into a field can be more than there is memory for — which
/// wasm, whose memory only grows, would have to find in full before the first
/// step. Past this the orbit grows as it goes, and is trimmed to its length at
/// the end.
const RESERVED: usize = 1 << 20;

/// The orbit of `center` and its table for a view whose `|δc|` reaches
/// `max_delta`.
pub fn compute_reference_orbit(center: &CBig, max_iterations: usize, bailout: f32, max_delta: f64) -> ReferenceOrbit {
    compute_orbit(center, max_iterations, bailout, None)
        .expect("nothing cancels it")
        .with_bla(max_delta)
}

/// The orbit of `center`, without a table; given up within [`CANCEL_STEPS`]
/// steps once `cancel` is set.
pub(crate) fn compute_orbit(
    center: &CBig,
    max_iterations: usize,
    bailout: f32,
    cancel: Option<&Cancel>,
) -> Result<ReferenceOrbit, Cancelled> {
    let mut values = Vec::with_capacity(max_iterations.saturating_add(1).min(RESERVED));
    let end = Running::new(HpComplex::new(center, bailout), bailout).run(&mut values, max_iterations, cancel)?;
    values.shrink_to_fit();
    Ok(ReferenceOrbit::of(center, values, bailout, end, max_iterations))
}

/// The orbit of the nucleus `center` of period `period`, one period long: `Z_0`
/// to `Z_p`, the last back at zero to the precision `center` was found at
/// ([`crate::nucleus::nucleus`]).
///
/// The loops rebase when they reach the end of an orbit, and here that is the
/// rebase `|Z_p + δ| < |δ|` would make anyway: `Z_p` is zero, so the pixel
/// carries on from `Z_0` with the same `δ`. One period is then as good as any
/// number of them, for any budget, and the orbit, its table and the GPU's copy
/// of both are the period's size rather than the budget's.
///
/// A nucleus is superattracting, which the orbit's `settling` records, so the
/// loops watch the pixels around it for settling too. Without a table:
/// [`ReferenceOrbit::with_bla`] adds one.
pub fn compute_periodic_orbit(center: &CBig, period: usize, max_iterations: usize, bailout: f32) -> ReferenceOrbit {
    let c = HpComplex::new(center, bailout);
    let mut z = c.zero();
    let mut values = Vec::with_capacity(period + 1);
    values.push(split_pair([0.0, 0.0]));
    for _ in 0..period {
        z.square_add(&c);
        values.push(split_pair(z.to_f64_parts()));
    }
    // The multiplier passes through Z_p, which is zero or next to it: no
    // finite rate says more than that the pixels settle at once.
    let settling = attracting(&values, period).map(|rate| rate.min(f64::from(f32::MAX)));

    // Back at zero after one period, for good: the values repeat exactly.
    let end = (Ended::OnePeriod(period), settling);
    ReferenceOrbit::of(center, values, bailout, end, max_iterations)
}

/// One pass of the loop, as [`Tally::pass`] sees it: from reference index `m`,
/// `stride` iterations on — a run of the table when `stride > 1`, otherwise one
/// exact step, `rescaled` or not — taking the scaled correction `(w, k)` from
/// `before` to `after`, before any rebase. `d` is `(δc/S₀, k₀)`.
#[derive(Clone, Copy, Debug)]
pub struct Pass {
    pub m: usize,
    pub stride: usize,
    pub rescaled: bool,
    /// Whether `d` held `δc/S` exactly going in; a pass where it did not is
    /// always `rescaled`.
    pub d_holds: bool,
    /// Whether the scale was pinned going in ([`PINNED`]).
    pub pinned: bool,
    pub before: ([f32; 2], i32),
    pub after: ([f32; 2], i32),
    pub d: ([f32; 2], i32),
}

/// What one pixel's loop did, pass by pass, for the tools that measure how far
/// the table skips and what it costs in accuracy (`tools/src/bin/bla_stats.rs`,
/// `bla_error.rs`). The renderers count nothing: their tally is `()`, whose
/// calls compile away.
pub trait Tally {
    fn pass(&mut self, _pass: &Pass) {}
    /// A lookup in the table, which found a run of `stride` (1 for none).
    fn lookup(&mut self, _stride: usize) {}
    fn rebase(&mut self) {}
    /// A row of the LA table ([`crate::la`]) taken, `stride` long: the pass
    /// [`Self::pass`] was just told of.
    fn row(&mut self, _stride: usize) {}
}

impl Tally for () {}

/// Every pass of one or more pixels' loops, counted.
#[derive(Clone, Copy, Debug, Default)]
pub struct LoopTally {
    pub pixels: u64,
    pub iterations: u64,
    pub passes: u64,
    pub lookups: u64,
    pub rescaled: u64,
    /// Passes taken by [`rescaled_step`] because `d` was out of range.
    pub out_of_range: u64,
    pub rebases: u64,
    /// Runs taken, by length: entry `j` counts the runs of `2^j`.
    pub runs: [u64; 32],
    /// LA rows taken, and the iterations they covered; not among `runs`.
    pub rows: u64,
    pub row_iterations: u64,
    /// Iterations the frame's head start made, in no pass.
    pub skipped: u64,
    /// Passes made with the scale pinned ([`PINNED`]).
    pub pinned: u64,
}

impl LoopTally {
    /// The iterations the passes made, where `iterations` counts a pixel that
    /// settled inside the set, and stopped there, as the whole budget.
    pub fn made(&self) -> u64 {
        let covered: u64 = self.runs.iter().enumerate().map(|(j, runs)| runs << j).sum();
        let steps = self.passes - self.runs.iter().sum::<u64>() - self.rows;
        steps + covered + self.row_iterations
    }
}

impl Tally for LoopTally {
    fn pass(&mut self, pass: &Pass) {
        self.passes += 1;
        self.rescaled += pass.rescaled as u64;
        self.out_of_range += !pass.d_holds as u64;
        self.pinned += pass.pinned as u64;
        if pass.stride > 1 {
            self.runs[pass.stride.ilog2() as usize] += 1;
        }
    }

    fn lookup(&mut self, _stride: usize) {
        self.lookups += 1;
    }

    fn rebase(&mut self) {
        self.rebases += 1;
    }

    fn row(&mut self, stride: usize) {
        self.rows += 1;
        self.row_iterations += stride as u64;
        // The pass was counted as a run of its length just before.
        self.runs[stride.ilog2() as usize] -= 1;
    }
}

impl LoopTally {
    /// The two tallies' counts added up.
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
        self.skipped += other.skipped;
        self.pinned += other.pinned;
        for (mine, theirs) in self.runs.iter_mut().zip(&other.runs) {
            *mine += theirs;
        }
        self
    }
}

/// [`iterate_carrying`] for one pixel, counted into a [`LoopTally`].
pub fn tally_perturbation(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    start: Option<&Series>,
) -> LoopTally {
    let mut tally = LoopTally {
        pixels: 1,
        ..LoopTally::default()
    };
    let (_, n) = iterate_tallied(orbit, d, scale_exponent, max_iterations, bailout, &mut tally, start);
    tally.iterations = n as u64;
    tally.skipped = start.map_or(0, |start| start.skip as u64);
    tally
}

/// [`tally_perturbation`] with the orbit's LA table ([`crate::la`]): what the
/// loop does where its rows pay.
pub fn tally_perturbation_linear(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    start: Option<&Series>,
) -> (f32, usize, LoopTally) {
    let mut tally = LoopTally {
        pixels: 1,
        ..LoopTally::default()
    };
    let (norm_sq, n) = iterate_carrying(
        orbit,
        d,
        scale_exponent,
        max_iterations,
        bailout,
        &mut tally,
        (&mut (), &mut ()),
        orbit.la_table(),
        start,
    );
    tally.iterations = n as u64;
    tally.skipped = start.map_or(0, |start| start.skip as u64);
    (norm_sq, n, tally)
}

/// [`iterate_carrying`] for one pixel, every pass handed to `tally` and nothing
/// carried.
#[inline(always)]
pub fn iterate_tallied<T: Tally>(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
    tally: &mut T,
    start: Option<&Series>,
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

/// Perturbation iteration with rebasing (Zhuoran's method), matching
/// `perturbation.wgsl` operation for operation so the CPU and the GPU render
/// the same image.
///
/// The invariant is `z_n = Z_m + δ`, where `m` indexes the reference orbit and
/// normally advances with `n`. When the reference stops being the dominant half
/// of that sum — either `|Z_m + δ| < |δ|`, or the stored orbit runs out — `m`
/// resets to 0 and `δ` absorbs the full value. `Z_0 = 0`, so the reset is exact.
///
/// The correction is carried scaled, `δ = S·w` with `S = 2^k`, which is what
/// lets 24 bits of mantissa reach any depth: only f32's exponent range falls
/// short. `d` is `δc/S`, of order one, and `scale_exponent` is the initial `k`.
///
/// Every multiply here that feeds an add is a [`fma`], nested exactly as
/// `perturbation.wgsl` nests it, and nothing that reaches the result divides
/// or calls a library function: that is what keeps the GPU's image this one's,
/// to the bit. Edit both together; the rules are in [`crate::float`].
///
/// Every pass is handed to `tally`. `dz` is carried beside `z` through each:
/// nothing, for a frame without shading, `()`, whose calls compile away — or `∂z/∂c`,
/// a [`crate::shading::Dzdc`], left as it was at the escape for the shading.
/// And beside it `stripes`, likewise `()` or a stripe sum
/// ([`crate::stripes`]), shown where each pass lands: the value itself, or
/// below [`TINY`], where `z` has lost its digits to f32's range, the scaled
/// `Z/S + w`, which has its argument.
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
    start: Option<&Series>,
) -> (f32, usize) {
    let values = &orbit.values;
    let bla = &*orbit.bla;
    let reference = &orbit.reference[..];
    let orbit_len = reference.len();
    // Rebasing restarts at Z_0 and immediately needs Z_1, so a usable reference
    // is at least two entries long.
    if orbit_len < 2 {
        return (0.0, max_iterations);
    }

    let over_scale = |i: usize, k: i32| reference_over_scale(&values[i], k);

    // `d = δc/S` is re-derived from where it started at every change of
    // scale, rather than rescaled in place: once rescaled into f32's
    // underflow it could never come back when `S` shrinks again.
    let (d0, k0) = (d, scale_exponent);
    let (mut d_re, mut d_im) = (d[0], d[1]);
    // `d` is `d0·2^(k0-k)` exactly only while [`scale_by`] holds it: it
    // saturates past 2^60, so a scale more than that below where it started —
    // a correction that fell that far below the pixel's own δc — leaves it too
    // small, and the pass is taken by [`rescaled_step`], which reads `d0` and
    // `k0` themselves and puts the scale back where `d` holds. A `d0` of zero
    // is zero at any scale. The test is the one a result too small to trust
    // already takes, against a bound that is f32's largest meanwhile, written
    // only where `k` is, so the common path tests nothing more.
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
    // Both change only where they are written below, so neither is recomputed
    // per pass; Z(m) is the value the escape test already loaded.
    let mut s = scale_by(1.0, k);
    let mut z = reference[0];
    // A flag tested every pass rather than a loop of its own: the branch
    // predicts perfectly, and two copies of the loop measured slower than one.
    let watch = orbit.watches_interior();
    let mut contraction = Contraction::new();
    // `2·z` for the next pass's step, as a value and an exponent: z itself
    // where it is in f32's range, z/S where it is not.
    let mut twice_z = ([0.0f32; 2], 0);
    // |w|², as the foot of each pass leaves it for the next one's lookup.
    let mut mag_sq = 0.0f32;
    // Whether corrections are pinned to one scale once they outgrow the table,
    // and whether this one is: see [`PINNED`].
    let pins = (L::ON || bla.scaled() || !fixed_scale(k0, bailout)) && bailout <= PINNED_BAILOUT;
    let mut pinned = false;
    // Whether to try the LA table's rows: not after a climb fails at its first
    // row, until the next rebase, as Imagina descends only — on the flight's
    // frames it held the failed climbs to one a rebase, from three to ten.
    let mut armed = true;
    // The next index a climb starts at, so the loop looks there only.
    let mut next_start = 0;
    let dc_size = size_of(d0, k0);

    // `z` itself, as the last pass left it.
    let (mut full_re, mut full_im) = (0.0f32, 0.0f32);
    // Where the frame's head start lands, if it has one, as the foot of a pass
    // there would leave it; but with stripes, whose sums take every iteration.
    if let Some(start) = start.filter(|_| !S::ON) {
        [w_re, w_im] = start.correction(d0);
        k = start.exponent;
        (m, n) = (start.skip, start.skip);
        z = reference[m];
        mag_sq = norm_sq(w_re, w_im);
        tiny = tiny_at(k);
        if pins && outgrown(mag_sq, k) {
            (w_re, w_im) = (scale_by(w_re, k - PINNED), scale_by(w_im, k - PINNED));
            k = PINNED;
            tiny = PINNED_LEAST;
            mag_sq = norm_sq(w_re, w_im);
            pinned = true;
        }
        (d_re, d_im) = (scale_by(d0[0], k0 - k), scale_by(d0[1], k0 - k));
        s = scale_by(1.0, k);
        (full_re, full_im) = (flush(fma(s, w_re, z[0])), flush(fma(s, w_im, z[1])));
        let twice = if chebyshev(full_re, full_im) >= TINY {
            ([2.0 * full_re, 2.0 * full_im], 0)
        } else {
            twice_scaled(values[m], [w_re, w_im], k)
        };
        if D::ON {
            dz.start(start.slope(d0), start.exponent - k0);
            dz.at_scaled(twice.0, twice.1);
        }
        if watch {
            contraction = Contraction::from(n);
            twice_z = twice;
        }
    }

    // Invariant: `m + 1 < orbit_len` on entry to each pass, so the indexing
    // below is in bounds. The rebase test at the foot of the loop restores it.
    while n < max_iterations {
        // A run must stop one short of the end so the escape test below still
        // has a reference value to read.
        let max_stride = (max_iterations - n).min(orbit_len - 1 - m);
        // Every multiply that feeds an add is an explicit fma, nested in the
        // order `perturbation.wgsl` nests them: see `crate::float`.
        let skip = if pinned {
            None
        } else {
            bla.lookup(m, mag_sq, k, max_stride)
        };
        if m & 1 == 1 && bla.levels > 0 && !pinned {
            tally.lookup(skip.map_or(1, |(stride, ..)| stride));
        }
        let (next_re, next_im, mut stride, exponent) = match skip {
            // δ(n+l) = a·δ(n) + b·δc. Both sides carry the same factor of S, so
            // this holds unchanged for w — over 2^exponent, which the stored
            // coefficients are, and which moves to the scale below.
            Some((stride, c, exponent)) => (
                fma(c[0], w_re, fma(-c[1], w_im, fma(c[2], d_re, -(c[3] * d_im)))),
                fma(c[0], w_im, fma(c[1], w_re, fma(c[2], d_im, c[3] * d_re))),
                stride,
                exponent,
            ),
            // w(n+1) = (Z(n) + z(n))·w(n) + d: 2·Z·δ + δ² is (2·Z + δ)·δ, and
            // the pass before left z = Z + δ. What f32 dropped of z is under its
            // rounding, but where the result is too small for that to hold,
            // and it is redone below.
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
        // A row of the LA table (`crate::la`), where one starts here, holds,
        // and is at least as long as the run just found: its result in place
        // of the run's or the step's, on its own scale. With `L` as `()` none
        // of this is compiled, nor with stripes on, whose sums have constants
        // only for the BLA's runs; nor while `d` is out of range, where every
        // pass is an exact step. A pass looks further only where a climb
        // starts, or after a rebase: a view that takes no row, as the flight's
        // frames do, is made of exact steps of a few nanoseconds, and testing
        // every pass for a start cost them 5-8%, where this costs 2%.
        let mut row = None;
        if L::ON && !S::ON && (m >= next_start || m == 0) {
            armed |= m == 0;
            if m == 0 || m > next_start {
                next_start = linear.table().starts.next(m);
            }
            if armed && m == next_start && tiny == TINY {
                let longer_than = skip.map_or(1, |(stride, ..)| stride);
                let at = (([w_re, w_im], k), (d0, k0));
                match linear
                    .table()
                    .pass(&values[m], m, at.0, at.1, dc_size, max_stride, longer_than)
                {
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
        let (before, before_holds, before_pinned) = (([w_re, w_im], k), tiny != OUT_OF_RANGE, pinned);
        let rescaled = chebyshev(next_re, next_im) < tiny;
        // Both ways the scale moves share one branch, off the common path:
        // with a second copy of it there, taken or not, the shader drew views
        // made of exact steps 3–14% slower.
        if rescaled || exponent != 0 {
            if rescaled {
                // Too small a result for its terms to have been in range, or
                // `d` out of its: one exact step instead, on a scale of its own.
                ([w_re, w_im], k) = rescaled_step(values[m], [w_re, w_im], k, d0, k0);
                stride = 1;
            } else {
                // A run over 2^exponent: its result is in units of S·2^exponent.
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
            rescaled,
            d_holds: before_holds,
            pinned: before_pinned,
            before,
            after: ([w_re, w_im], k),
            d: (d0, k0),
        });
        if row.is_some() && !rescaled {
            tally.row(stride);
        }
        if watch && n > 0 {
            match (row, skip) {
                // A row multiplies `∂z/∂z₁` by `A·2·z`.
                (Some(row), _) => {
                    let (f, e) = row_factor(&row, twice_z);
                    contraction.apply(f, e)
                }
                (None, Some((_, c, _))) if stride > 1 => contraction.apply([c[0], c[1]], exponent),
                _ => contraction.apply(twice_z.0, twice_z.1),
            }
        }
        // ∂z/∂c through the same pass: a run's `a·u + b`, over its exponent,
        // or a step's `2·z·u + 1` with the z recorded below on the pass before.
        if D::ON {
            match (row, skip) {
                // A row's `A·2·z·u + B`, its coefficients on scales of their own.
                (Some(row), _) => dz.row(row.a, row.a_exp, row.b, row.b_exp),
                (None, Some((_, c, _))) if stride > 1 => dz.run([c[0], c[1]], [c[2], c[3]], exponent),
                _ => dz.step(),
            }
        }
        n += stride;
        m += stride;

        // Escape is decided unscaled: Z is of order one there, and S·w is
        // either of order one too or so small that z = Z, which is the answer.
        z = reference[m];
        (full_re, full_im) = (flush(fma(s, w_re, z[0])), flush(fma(s, w_im, z[1])));
        let full_norm_sq = norm_sq(full_re, full_im);
        // The z the next step of ∂z/∂c multiplies by, and the escaped one the
        // shading reads; where it is too small for f32, on a scale of its own.
        if D::ON {
            if chebyshev(full_re, full_im) >= TINY {
                dz.at([full_re, full_im]);
            } else {
                let (twice, scale) = twice_scaled(values[m], [w_re, w_im], k);
                dz.at_scaled(twice, scale);
            }
        }
        if S::ON {
            stripes.pass(m - stride, stride, || {
                if chebyshev(full_re, full_im) >= TINY {
                    [full_re, full_im]
                } else {
                    let zs = over_scale(m, k);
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
            twice_z = if chebyshev(full_re, full_im) >= TINY {
                ([2.0 * full_re, 2.0 * full_im], 0)
            } else {
                twice_scaled(values[m], [w_re, w_im], k)
            };
        }
        // Rebasing is decided scaled, where both sides are of order S.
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

        // Keep |w| near one. |Z| is bounded, so this is rare. A pinned one
        // moves only where a rebase has left it small enough for the table.
        if (!pinned && needs_rescale(mag_sq)) || (pinned && mag_sq < PINNED_LEAST) {
            // Halving the exponent brings |w|² into [½, 2) — within the
            // 2^60 `scale_by` moves a value by, so that `w` and `k` move
            // together; a `w` further out takes another pass. A zero, which
            // only a pinned one can be here, stays where it is.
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
            tiny = PINNED_LEAST;
            mag_sq = norm_sq(w_re, w_im);
            pinned = true;
        }
    }

    (0.0, max_iterations)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::testing::{Random, bits, state};

    /// The plain loop, as a frame without shading or stripes runs it.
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

    /// One table entry, found the way [`BlaTable::lookup`] finds it: its
    /// coefficients, whole, and its radius.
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

    /// The radius a word holds, unscaled.
    fn radius(word: u32) -> f64 {
        if word == 0 {
            return 0.0;
        }
        let fraction = (word & ((1 << RADIUS_BITS) - 1)) as f64 / (1 << RADIUS_BITS) as f64;
        (1.0 + fraction) * pow2(-((word >> RADIUS_EXPONENT_SHIFT) as i32))
    }

    /// The word [`pack`] stores a radius of `r` in.
    fn word(r: f64) -> u32 {
        pack(&Bla {
            a: [1.0, 0.0],
            b: [1.0, 0.0],
            r,
        })
        .1
    }

    /// `δc` handed over the way the renderers hand it over: divided by the view
    /// scale `S = 2^k`, so the loop sees a correction of order one.
    fn iterate(
        orbit: &ReferenceOrbit,
        dc_re: f64,
        dc_im: f64,
        extent: f64,
        max_iterations: usize,
        bailout: f32,
    ) -> (f32, usize) {
        let k = scale_exponent_for(extent);
        let unscale = (2.0f64).powi(-k);
        let d = [(dc_re * unscale) as f32, (dc_im * unscale) as f32];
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

    /// Perturbation must reproduce direct iteration pixel for pixel — except on
    /// the boundary, which a one-ULP nudge of `c` reveals: where that alone
    /// moves the direct count, no f32 loop can be held to an exact answer, and
    /// the perturbed one only has to land inside the spread the nudge shows.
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
                let (_, direct) = direct_iterate(c_re, c_im, max_iter, bailout as f64);
                let ulp = c_re.abs() * f32::EPSILON as f64;
                let (_, nudged) = direct_iterate(c_re + ulp, c_im, max_iter, bailout as f64);

                let spread = direct.abs_diff(nudged);
                assert!(
                    pert.abs_diff(direct) <= spread,
                    "dc=({dc_re}, {dc_im}): perturbed {pert} vs direct {direct}, \
                     which one f32 ULP of c moves only to {nudged}"
                );
            }
        }
    }

    /// Every pixel of a grid `half_range` either side of the reference escapes
    /// with the table when it does without.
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

    /// One period of a nucleus's orbit draws what direct iteration draws: the
    /// rebase at its end, where it is back at zero, carries every pixel on
    /// through the periods after.
    #[test]
    fn one_period_of_a_nucleus_matches_direct_iteration() {
        let found = crate::nucleus::nucleus(&complex_from_f64(-1.754, 0.0, 128), 3, 1.0).unwrap();
        let [re, im] = to_f64_parts(&found.c);
        let range = 0.02;
        let orbit = compute_periodic_orbit(&found.c, found.period, 2000, 4.0).with_bla(2.0 * range);
        assert_eq!(orbit.values.len(), 4);
        assert!(orbit.serves(1 << 20) && orbit.never_escapes() && orbit.watches_interior());
        assert_grid_matches_direct(&orbit, re, im, 21, range, 500, 4.0);
        // A table rebuilt for a wider view keeps it periodic.
        assert!(orbit.with_bla(0.1).serves(1 << 20));
        assert!(!make_orbit(-1.754, 0.0, 500, range).serves(1 << 20));
    }

    /// One period of a nucleus sizes the budget as the whole budget of its
    /// orbit does, rather than as an orbit cut short after one period: a
    /// small period held at a budget of 2000 asked for more, as if the view
    /// were still descending, where the whole orbit says it is interior.
    #[test]
    fn one_period_of_a_nucleus_sizes_the_budget_as_the_whole_orbit_does() {
        let found = crate::nucleus::nucleus(&complex_from_f64(-1.754, 0.0, 128), 3, 1.0).unwrap();
        for budget in [100, 2000] {
            let periodic = compute_periodic_orbit(&found.c, found.period, budget, 4.0);
            let whole = compute_reference_orbit(&found.c, budget, 4.0, 1e-10);
            for spacing in [1e-6, 1e-12] {
                assert_eq!(
                    periodic.iterations_for_detail(spacing, 4.0),
                    whole.iterations_for_detail(spacing, 4.0),
                    "budget {budget}, spacing {spacing}"
                );
            }
        }
    }

    #[test]
    fn bla_run_matches_exact_iteration() {
        // Radii are 2·ε·|Z|, so a run survives the pull-back through |δc| only
        // once the view is smaller than that — the regime perturbation is for.
        let max_delta = 1e-24;
        let orbit = make_orbit(-0.75, 0.1, 1000, max_delta);

        let level = 3usize;
        let stride = 2usize << level;
        assert!(orbit.bla.levels() > level, "orbit is too short for a level-{level} run");
        // The table starts at index 1.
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

    /// The table as it was once built, a whole level at a time, to check the
    /// one-pass build against: `(coefficients, radii, level0, levels)`.
    fn build_by_levels(values: &[OrbitValue], max_delta: f64) -> (Vec<[f32; 4]>, Vec<u32>, usize, usize) {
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
        (coefficients, radii, level0, levels)
    }

    /// The one-pass build makes the table a level at a time would, bit for
    /// bit: on orbits of every parity, short ones, ones of whole blocks and
    /// of blocks and a part, ones whose longest runs pass what f32 holds, and
    /// an attracting cycle whose `a` underflows.
    #[test]
    fn the_one_pass_table_is_the_level_by_level_one() {
        let deep = complex_from_f64(0.0, 1.0, 400) + complex_from_f64(2.5e-101, 1.1e-101, 400);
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
            (deep, 8000, 2e-100),
        ];
        for (centre, length, max_delta) in cases {
            let values = compute_reference_orbit(&centre, length, 65536.0, max_delta).values;
            let table = BlaTable::build(&values, max_delta);
            let (coefficients, radii, level0, levels) = build_by_levels(&values, max_delta);
            assert_eq!(
                (table.level0, table.levels),
                (level0, levels),
                "{length} at {max_delta:e}"
            );
            assert_eq!(bits(&table.coefficients), bits(&coefficients));
            assert_eq!(table.radii, radii);
            assert_eq!(table.coefficients.capacity(), table.coefficients.len());
        }
    }

    /// The same on made-up orbits of every length to a few blocks, and of
    /// whole blocks and a part past that: values of every size, so runs open
    /// and close anywhere in a block and levels die at any height, through
    /// coefficients past f32's range and radii in its subnormals.
    #[test]
    fn the_one_pass_table_is_the_level_by_level_one_at_every_length() {
        let mut random = Random::new();
        let lengths = (0..700).chain((2..40).flat_map(|blocks| [128 * blocks, 128 * blocks + 1, 128 * blocks + 2]));
        for length in lengths {
            let magnitude = [1e-30, 1e-6, 0.5, 2.0, 1e7][(random.next() % 5) as usize];
            // How rare the values are that close every run through them.
            let rarity = [16, 1024, u64::MAX][(random.next() % 3) as usize];
            let values: Vec<OrbitValue> = (0..length)
                .map(|_| {
                    let mut part = || match random.next() % rarity {
                        0 => 0.0,
                        1 => 1e30,
                        2 => 1e-300,
                        _ => ((random.next() >> 11) as f64 / (1u64 << 53) as f64 - 0.5) * magnitude,
                    };
                    split_pair([part(), part()])
                })
                .collect();
            for max_delta in [1e-40, 1e-25, 1e-12] {
                let table = BlaTable::build(&values, max_delta);
                let (coefficients, radii, level0, levels) = build_by_levels(&values, max_delta);
                let at = format!("length {length}, |Z| ~ {magnitude:e}, δc {max_delta:e}");
                assert_eq!((table.level0, table.levels), (level0, levels), "{at}");
                assert_eq!(bits(&table.coefficients), bits(&coefficients), "{at}");
                assert_eq!(table.radii, radii, "{at}");
            }
        }
    }

    #[test]
    fn bla_radius_shrinks_with_level() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        // The lookup stops at the first level that fails, which is only correct
        // because merging never widens a radius.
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
            // Index 1 starts a run of every length.
            let k = scale_exponent_for(max_delta);
            table.lookup(1, 0.0, k, usize::MAX).map_or(0, |(stride, ..)| stride)
        };
        // A narrower view leaves more room in the pull-back.
        let wide = longest(1e-10);
        let deep = longest(1e-20);
        assert!(deep > wide, "deeper zoom should skip further: wide={wide}, deep={deep}");
    }

    #[test]
    fn dc_zero_matches_reference_non_escaping() {
        let orbit = make_orbit(-0.5, 0.0, 100, 0.01);
        assert_eq!(orbit.escape_iteration(), 100, "Reference should not escape");

        let (_, iterations) = iterate(&orbit, 0.0, 0.0, 0.01, 100, 4.0);
        assert_eq!(
            iterations, 100,
            "dc=0 with non-escaping reference should give max_iterations"
        );
    }

    #[test]
    fn dc_zero_matches_reference_escaping() {
        let orbit = make_orbit(0.3, 0.0, 100, 0.01);
        let ref_escape = orbit.escape_iteration();
        assert!(ref_escape < 100, "Reference should escape, got {ref_escape}");

        let (_, direct_iter) = direct_iterate(0.3, 0.0, 100, 4.0);
        assert_eq!(
            ref_escape, direct_iter,
            "Reference orbit escape should match direct iteration"
        );

        let (norm, pert_iter) = iterate(&orbit, 0.0, 0.0, 0.01, 100, 4.0);
        assert_eq!(
            pert_iter, direct_iter,
            "Perturbation dc=0 should match direct: pert={pert_iter}, direct={direct_iter}"
        );
        assert!(norm > 4.0, "Should have escaped norm");
    }

    #[test]
    fn perturbation_matches_direct_small_dc() {
        let orbit = make_orbit(-0.5, 0.0, 200, 0.01);
        assert_eq!(orbit.escape_iteration(), 200, "Reference should not escape");

        let test_cases: &[(f64, f64)] = &[(0.001, 0.001), (-0.005, 0.003), (0.0, 0.008), (0.009, 0.0)];

        for &(dc_re, dc_im) in test_cases {
            let (pert_norm, pert_iter) = iterate(&orbit, dc_re, dc_im, 0.01, 200, 4.0);
            let (direct_norm, direct_iter) = direct_iterate(-0.5 + dc_re, dc_im, 200, 4.0);

            assert_eq!(
                pert_iter, direct_iter,
                "Iteration mismatch for dc=({dc_re}, {dc_im}): pert={pert_iter}, direct={direct_iter}"
            );
            if direct_iter < 200 {
                let rel_diff = (pert_norm as f64 - direct_norm).abs() / direct_norm.max(1e-30);
                assert!(
                    rel_diff < 1e-5,
                    "Norm mismatch for dc=({dc_re}, {dc_im}): pert={pert_norm}, direct={direct_norm}"
                );
            }
        }
    }

    /// An orbit holds its own length, not its budget: one that escapes at
    /// once costs nothing for a budget past any memory, which reserving the
    /// whole budget up front made an abort.
    #[test]
    fn an_orbit_holds_its_length_not_its_budget() {
        let escaping = make_orbit(0.3, 0.0, usize::MAX, 0.01);
        assert!(escaping.escape_iteration() < 100);
        assert_eq!(escaping.values.capacity(), escaping.values.len());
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
    fn escaping_reference_non_escaping_pixel() {
        let orbit = make_orbit(0.3, 0.0, 200, 0.5);
        assert!(orbit.escape_iteration() < 200, "Reference should escape");

        let dc_re = -0.8;
        let dc_im = 0.0;

        let (pert_norm, pert_iter) = iterate(&orbit, dc_re, dc_im, 0.5, 200, 4.0);
        let (direct_norm, direct_iter) = direct_iterate(0.3 + dc_re, dc_im, 200, 4.0);

        assert_eq!(
            pert_iter, direct_iter,
            "Interior pixel: pert={pert_iter}, direct={direct_iter}"
        );
        assert_eq!(pert_norm as f64, direct_norm, "Both should be 0.0 for interior");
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
        // dc up to magnitude 1.0 — tests regime where delta dominates the reference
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
    fn max_iterations_constrains_result() {
        let orbit = make_orbit(0.3, 0.0, 20, 0.01);
        let ref_escape = orbit.escape_iteration();
        assert!(ref_escape < 20);

        let (_, direct_5) = direct_iterate(0.3, 0.0, 5, 4.0);
        let (_, pert_5) = iterate(&orbit, 0.0, 0.0, 0.01, 5, 4.0);

        if ref_escape > 5 {
            assert_eq!(pert_5, 5, "Should be capped at max_iterations=5");
        } else {
            assert_eq!(pert_5, direct_5, "Should match direct at max_iterations=5");
        }
    }

    #[test]
    fn orbit_values_match_direct() {
        let orbit = make_orbit(-0.5, 0.0, 50, 0.01);

        let mut z_re = 0.0;
        let mut z_im = 0.0;
        for (i, v) in orbit.values.iter().enumerate().take(50) {
            let [ref_re, ref_im] = unsplit(*v);
            let err = ((ref_re - z_re).powi(2) + (ref_im - z_im).powi(2)).sqrt();
            assert!(
                err < 1e-6,
                "Orbit value mismatch at step {i}: orbit=({ref_re},{ref_im}) vs direct=({z_re},{z_im})"
            );

            let new_re = z_re * z_re - z_im * z_im - 0.5;
            z_im *= 2.0 * z_re;
            z_re = new_re;
        }
    }

    /// A 1920 × 1080 view's half-extents at a zoom of `zoom_x`.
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
        // A spacing of 1.1e-7 is wider than 1e-7, and so plenty below |c| = 1 ...
        let zoom = extents(1.1e-7 * 1920.0 / 2.0);
        assert!(!needs_perturbation(zoom, 1920, [-0.75, 0.1]));
        // ... but under one ulp at |Re c| = 1.75, where f32 steps by 1.19e-7.
        assert!(needs_perturbation(zoom, 1920, [-1.75, 0.0]));
    }

    #[test]
    fn needs_perturbation_measures_the_whole_view() {
        // Centred below Im c = 1, but reaching past it by 1.2e-4, into the
        // binade where f32 steps by 1.19e-7: wider than these pixels.
        let zoom = extents(1.05e-7 * 1920.0 / 2.0);
        assert!(needs_perturbation(zoom, 1920, [0.0, 0.9999]));
        assert!(needs_perturbation(zoom, 1920, [-0.9999, 0.0]));
        // Kept clear of it, the view is drawn directly.
        assert!(!needs_perturbation(zoom, 1920, [0.0, 0.999]));
    }

    /// At 1e-100 the longest runs' coefficients pass anything f32 can hold:
    /// they are stored over an exponent the loop folds into its scale, and
    /// still land every pixel where the exact loop does. Saturating the radius
    /// by value let them through while they were plain f32, and this is the
    /// depth where every pixel went wrong.
    #[test]
    fn bla_grid_matches_exact_loop_at_1e_100() {
        let precision = 400;
        let center = complex_from_f64(0.0, 1.0, precision) + complex_from_f64(2.5e-101, 1.1e-101, precision);
        let max_delta = 2.0e-100;
        let orbit = compute_reference_orbit(&center, 8000, 65536.0, max_delta);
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

    /// `2·z` past f32's range on a scale of its own: exact for a `Z` and an
    /// `S·w` of any size, where `Z/S` would have saturated at `2^60`.
    #[test]
    fn a_tiny_z_is_doubled_on_its_own_scale() {
        let value = split_pair([1.5 * 2f64.powi(-494), -0.75 * 2f64.powi(-497)]);
        let whole = |(twice, scale): ([f32; 2], i32)| [twice[0] as f64 * pow2(scale), twice[1] as f64 * pow2(scale)];
        // S = 2^-554 and w = 2^58·(-1, 1): z = Z + S·w with Z/S = 1.5·2^60.
        let got = whole(twice_scaled(value, [-2f32.powi(58), 2f32.powi(58)], -554));
        let want = [
            2.0 * (1.5 * 2f64.powi(-494) - 2f64.powi(-496)),
            2.0 * (-0.75 * 2f64.powi(-497) + 2f64.powi(-496)),
        ];
        assert_eq!(got, want);
        // A zero Z leaves S·w alone, and a zero w leaves Z.
        assert_eq!(
            whole(twice_scaled([0.0; 4], [3.0, -1.0], -900)),
            [6.0 * pow2(-900), -2.0 * pow2(-900)]
        );
        assert_eq!(
            whole(twice_scaled(value, [0.0, 0.0], -900)),
            [3.0 * pow2(-494), -1.5 * pow2(-497)]
        );
    }

    /// `∂z/∂c` from the f32 loop — through its BLA runs, rebases and changes
    /// of scale — against the same derivative from plain f64 perturbation
    /// around the same reference, step by step, at 1e-100: where both escape
    /// at the same count, the distance estimates they give agree closely.
    #[test]
    fn the_derivative_follows_exact_perturbation_at_depth() {
        let precision = 400;
        let center = complex_from_f64(0.0, 1.0, precision) + complex_from_f64(2.5e-101, 1.1e-101, precision);
        let (extent, max_iterations, bailout) = (1e-100, 8000, 65536.0f32);
        let orbit = compute_reference_orbit(&center, max_iterations, bailout, 2.0 * extent);
        assert!(orbit.bla.levels() > 0);
        let values: Vec<[f64; 2]> = orbit.values.iter().map(|&v| unsplit(v)).collect();
        // `(|z|, |u|)` at the escape, and its count.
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
        let k = scale_exponent_for(extent);
        let (grid, mut errors, mut capped) = (12, Vec::new(), 0);
        for py in 0..grid {
            for px in 0..grid {
                let dc = [
                    (px as f64 / (grid - 1) as f64 * 2.0 - 1.0) * extent,
                    (py as f64 / (grid - 1) as f64 * 2.0 - 1.0) * extent,
                ];
                let d = [(dc[0] * 2f64.powi(-k)) as f32, (dc[1] * 2f64.powi(-k)) as f32];
                // The truth at the very δc the loop sees.
                let seen = [d[0] as f64 * 2f64.powi(k), d[1] as f64 * 2f64.powi(k)];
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
        eprintln!("compared {} median {median:e} worst {worst:e}", errors.len());
        // In log2: a ten-thousandth is 0.007%, a hundredth 0.7%.
        assert!(median < 1e-4 && worst < 1e-2, "median {median:e}, worst {worst:e}");
    }

    /// The stored orbit and the f64 orbit of the same `c` answer the budget
    /// question the same way: the deep path reads its reference, the shallow
    /// one iterates the centre itself. To within a step: the stored orbit keeps
    /// 24-bit mantissas, so its derivative can cross the target one later —
    /// and so past the escape it is about to make, which says the same.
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
        // Escapes before the bands get finer than a pixel: its escape is the answer.
        let escape = test_orbit_f64(2.0, 2.0, 500, 65536.0);
        assert_eq!(detail((2.0, 2.0), 500, 3e-6), DetailIterations::Escaped(escape));
        // Superattracting: the derivative never grows.
        assert_eq!(detail((0.0, 0.0), 300, 3e-6), DetailIterations::Bounded);
        // Bounded long enough for the bands around it to pass a coarse pixel:
        // the derivative answers before the orbit escapes, at 3088.
        let near = (-0.743643887037151, 0.131825904205330);
        assert!(matches!(detail(near, 5000, 3e-6), DetailIterations::Sufficient(n) if n < 3088));
        // On the boundary and deep, cut short while the derivative was still
        // climbing: more is needed than was run. (This point escapes at 3088.)
        let seahorse = (-0.743643887037151, 0.131825904205330);
        assert!(matches!(detail(seahorse, 1000, 3e-14), DetailIterations::Truncated(n) if n > 1000));
        // No spacing, nothing to size against.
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
        // A cycle certified within a short orbit asks for more all the same.
        assert_eq!(verdict(30.0, 10.0, Attracted, 100), DetailIterations::Truncated(300));
        // Halfway to the target after 100: about 200 in all.
        assert_eq!(verdict(60.0, 30.0, CutShort, 100), DetailIterations::Truncated(200));
        // However little the derivative grew, an orbit cut short asks for more.
        assert_eq!(verdict(60.0, 3.0, CutShort, 100), DetailIterations::Truncated(2000));
        // Never less than one more than was run.
        assert_eq!(verdict(25.0, 30.0, CutShort, 100), DetailIterations::Truncated(101));
        // An estimate past anything representable doubles instead.
        assert_eq!(
            verdict(f64::INFINITY, 30.0, CutShort, 100),
            DetailIterations::Truncated(200)
        );
        assert_eq!(verdict(30.0, 0.0, CutShort, 100), DetailIterations::Truncated(200));
    }

    /// Where the orbit of 0 settles, if the watch certifies it within `limit`
    /// iterations, or where it escapes.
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

    /// Interior points are certified, quickly where their cycle attracts
    /// strongly; nothing on the boundary or outside is, however slowly it
    /// moves — the parabolic points and the orbits creeping past them are where
    /// a small derivative looks like a settled one.
    #[test]
    fn only_orbits_settling_onto_attracting_cycles_are_certified() {
        for (c, by) in [
            ((0.0, 0.0), 1),
            ((-0.122_561_166_876_65, 0.744_861_766_619_74), 10),
            ((-1.754_877_666_246_693, 0.0), 10),
            ((0.2, 0.0), 30),
            ((0.2499, 0.0), 1 << 14),
            ((-0.74, 0.01), 1000),
            // Beside the root of the period-4 bulb, on either side of it.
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
            ((-0.743_643_887_037_151, 0.131_825_904_205_33), Some(3089)),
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

    /// A reference that repeats exactly in high precision is attracted when the
    /// cycle it repeats pulls in, and the verdict on it says no budget helps.
    #[test]
    fn a_reference_settled_onto_its_cycle_is_bounded() {
        let orbit = make_orbit(-0.122_561_166_876_65, 0.744_861_766_619_74, 5000, 1e-4);
        assert!(orbit.settling.is_some() && orbit.never_escapes());
        assert_eq!(orbit.iterations_for_detail(1e-12, 4.0), DetailIterations::Bounded);
        let p3: Vec<OrbitValue> = [[0.0, 0.0], [0.1, 0.0], [0.0, 0.0], [0.1, 0.0]]
            .map(split_pair)
            .to_vec();
        assert!(attracting(&p3, 2).is_some());
        let repelling: Vec<OrbitValue> = [[0.0, 0.0], [2.0, 0.0], [-2.0, 0.0]].map(split_pair).to_vec();
        assert!(attracting(&repelling, 2).is_none());
    }

    /// The loops watch for pixels settling only around a reference proven to
    /// settle, and fast enough for the watch to pay within the budget.
    #[test]
    fn only_a_quickly_settling_reference_is_watched_around() {
        // A nucleus: superattracting, settled within a few periods.
        let nucleus = make_orbit(-0.122_561_166_876_65, 0.744_861_766_619_74, 5000, 1e-4);
        assert!(nucleus.settling.is_some_and(|rate| rate > 1.0) && nucleus.watches_interior());
        // Inside the cardioid by its cusp: settled, but by a few hundredths of
        // a bit an iteration — too slowly to catch a pixel within 5000.
        let slow = make_orbit(0.2499, 0.0, 5000, 1e-4);
        assert!(slow.settling.is_some_and(|rate| rate < 0.05), "{:?}", slow.settling);
        assert!(!slow.watches_interior());
        // Escaping: nothing settles.
        let escaping = make_orbit(0.3, 0.0, 5000, 1e-4);
        assert!(escaping.settling.is_none() && !escaping.watches_interior());
        assert_eq!(settles_within(1e3), 512.0);
    }

    /// The contraction an attracting cycle gives settles a pixel within a few
    /// windows; neither a dip near zero that the next period undoes, nor the
    /// `n⁻²` creep past a cusp, ever does.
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
        // A multiplier of 0.9 per period of three.
        let cycle = |n: usize| {
            if n.is_multiple_of(3) {
                ([0.9, 0.0], 0)
            } else {
                ([1.0, 0.0], 0)
            }
        };
        assert_eq!(run(&cycle), Some(4096));
        // Down by 2^100 once a period of 81, back up across the rest of it.
        let dips = |n: usize| match n % 81 {
            0 => ([1.0, 0.0], -100),
            r if r <= 50 => ([1.0, 0.0], 2),
            _ => ([1.0, 0.0], 0),
        };
        assert_eq!(run(&dips), None);
        // Creeping past the cusp at 0.25, where 2z = 1 - 2/n.
        let creep = |n: usize| ([1.0 - 2.0 / (n + 2) as f32, 0.0], 0);
        assert_eq!(run(&creep), None);
        // A derivative that vanishes outright, at a nucleus, settles too.
        assert_eq!(run(&|_| ([0.0, 0.0], 0)), Some(128));
        // One that grows past f32 and back is carried by its exponent.
        let swing = |n: usize| if n < 400 { ([1e6, 0.0], 0) } else { ([1e-6, 0.0], 0) };
        assert!(run(&swing).is_some());
    }

    /// A first half with no `δ` term leaves only `b_x·δc` for the second to
    /// take, and the composite holds exactly where that one does.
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

    /// Below f32's range a step's terms vanish: the one exact step with
    /// explicit exponents puts the result on its own scale instead, and a
    /// pixel at the reference itself keeps its scale.
    #[test]
    fn a_rescaled_step_carries_terms_past_f32() {
        // δ = 2^-200, Z = 2^-150, δc = 2^-420: 2·Z·δ = 2^-349 dominates, and
        // in units of S = 2^-200 every term is past f32's range.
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

    /// A derivative too large even for its own exponent passes any target, and
    /// the profile stops there.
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
    }

    /// Every step's answer, as the profile was once kept, to check the
    /// checkpoints against.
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

    /// The checkpoints stop exactly where a walk over every answer does, for
    /// every target that walk can tell apart: each answer and the gaps
    /// between, block boundaries included, and past the end.
    #[test]
    fn the_checkpointed_profile_stops_where_every_answer_would() {
        for (c, length) in [
            ((-0.743643887037151, 0.131825904205330), 3000),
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
    fn pow2_or_zero_saturates() {
        assert_eq!(pow2_or_zero(10), 1024.0);
        assert_eq!(pow2_or_zero(-2000), 0.0);
        assert_eq!(pow2_or_zero(2000), f64::INFINITY);
    }

    #[test]
    fn the_high_precision_escape_test_matches_f64() {
        for c in [(0.3, 0.5), (-0.75, 0.1), (0.26, 0.0), (-2.0, 0.0), (-0.1, 0.1)] {
            let hp = test_orbit_hp(&complex_from_f64(c.0, c.1, 128), 300, 65536.0);
            assert_eq!(hp, test_orbit_f64(c.0, c.1, 300, 65536.0), "c {c:?}");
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
        // Seahorse Valley's runs at this depth are short enough to store
        // whole, and an empty table has none to scale.
        assert!(!table.scaled() && !BlaTable::build(&[], 1e-24).scaled());
        let entries: usize = (0..table.levels()).map(|level| table.level0() >> level).sum();
        assert_eq!(table.coefficients().len(), entries);
        assert_eq!(table.radii().len(), entries);
        // An index past a level's entries finds no run, and nor does index 0.
        assert!(table.lookup(1 + 2 * table.level0(), 0.0, 0, usize::MAX).is_none());
        assert!(table.lookup(0, 0.0, 0, usize::MAX).is_none());
    }

    /// The shortcut the loop takes for stored orbit values gives exactly what
    /// the general scaling does — flushed where that is subnormal — for every
    /// mantissa [`split`] can store, at every exponent, the edge of the
    /// subnormals included.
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
        // And split keeps every mantissa it stores within [1, 2].
        for v in [
            1e-300f64,
            3e-39,
            1.1754943e-38,
            0.999_999_999_999,
            1.0,
            2.0 - 1e-16,
            7.5,
            -3.3e5,
        ] {
            let (m, _) = split(v);
            assert!((1.0..=2.0).contains(&m.abs()), "{v}: {m}");
        }
    }

    /// The vectorizer's barrier hands back every value bit for bit: signed
    /// zeros, subnormals, infinities and a NaN's payload included.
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
            // Z from past f32's range up to the bailout, Z/S anywhere from
            // below f32's range to past the 2^60 it saturates at, and |w|
            // within a few powers of two of that, where the gate's answer
            // turns, or anywhere at all.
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
                // Now and then a part that is zero, or one far smaller.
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
        // The samples sit where both answers occur, and most are skipped.
        assert!(fired > 10_000 && skipped > 200_000, "{fired} fired, {skipped} skipped");
    }

    /// `Z/S` saturates at `2^60`, and a run can leave `w` past `2^59` before
    /// the loop rescales it. There the saturated `Z/S` cancelled most of `w`
    /// and the test passed where `|Z/S|` was `2^139` times `|w|`: beside the
    /// minibrot at 1e-60 that rebased one pixel in 350 onto a `z` near zero
    /// it was nowhere near, and drew it inside. Against the same test in f64,
    /// where nothing saturates, for `Z/S` from far below `w` to far past
    /// `2^60` and `|w|` up to `2^63`: the answers differ only at a tie f32's
    /// rounding cannot settle, and a rebase leaves `Z/S + w` to f32's rounding.
    #[test]
    fn the_rebase_test_holds_where_z_over_s_saturates() {
        let mut random = Random::new();
        let (mut shifted, mut fired, mut saturated_wrongly) = (0, 0, 0);
        for _ in 0..1_000_000 {
            let w_exponent = random.below(63);
            // Z/S anywhere, or within a few powers of two of w, where the
            // answer turns.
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
            // The unscaled test, as the loops took it before.
            let zs = reference_over_scale(&value, k);
            let unscaled = norm_sq(zs[0] + w[0], zs[1] + w[1]) < w_sq;
            saturated_wrongly += (unscaled && exact_sq > (1.0 + 1e-5) * w_sq64) as usize;
            shifted += (rebase_shift(w_sq) > 0) as usize;
            fired += closer as usize;
        }
        // The samples reach the cases the unscaled test got wrong, and both
        // answers occur on the scaled path.
        assert!(
            saturated_wrongly > 1000 && shifted > 100_000 && fired > 100_000,
            "{saturated_wrongly} saturated wrongly, {shifted} shifted, {fired} fired"
        );
    }

    /// The pixels `the_rebase_test_holds_where_z_over_s_saturates` is about:
    /// a row beside the minibrot at 1e-60, at 320x180, that escapes between
    /// iterations 3590 and 4241. A run of 32 left their `w` at `2^60` where
    /// `|Z|` is one and `S` is `2^-199`, the rebase test passed on the
    /// saturated `Z/S`, and every one of them was drawn inside. With the table
    /// they now escape where the loop without it does.
    #[test]
    fn a_long_run_rebases_no_pixel_beside_a_deep_minibrot_onto_zero() {
        let mut m = state("minibrot60");
        m.set_resolution(320, 180);
        m.update_perturbation_state();
        let orbit = m.active_orbit().expect("drawn by perturbation").clone();
        let exact = orbit.without_bla();
        let basis = m.perturbation_basis(320.0, 180.0);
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
    fn the_rescale_test_on_bits_is_the_test_on_values() {
        let by_value = |w_sq: f32| w_sq > 1e12 || (f32::MIN_POSITIVE..1e-12).contains(&w_sq);
        let edges = [0.0, f32::MIN_POSITIVE, 1e-12, 1e12, f32::INFINITY, f32::NAN].map(f32::to_bits);
        let around = edges
            .iter()
            .flat_map(|&b| [b.wrapping_sub(1), b, b + 1].map(|b| [b, b | 1 << 31]));
        // Every exponent with a spread of mantissas, signs and NaNs included.
        let spread = (0..u32::MAX / 4099).map(|i| i * 4099);
        for bits in around.flatten().chain(spread) {
            let w_sq = f32::from_bits(bits);
            assert_eq!(needs_rescale(w_sq), by_value(w_sq), "{w_sq:e} ({bits:#x})");
        }
    }

    #[test]
    fn scaled_radius_saturates_the_value_not_the_exponent() {
        // At k = -200 a radius of 1e-40 is 1e-40 · 2^200 ≈ 1.6e20 in scaled units:
        // far past any |w|, so the run applies. Clamping the exponent at 100
        // instead made it 1.3e-10 and rejected it.
        assert_eq!(scaled_radius(word(1e-40), -200), 1e18);
        // In range it is exact, to the bits the word keeps.
        assert_eq!(scaled_radius(word(0.75), -3), 6.0);
        assert_eq!(scaled_radius(word(0.0), -900), 0.0);
        // Past f64's range of radii, below f32's normal range, and at the
        // edges of both.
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

    /// A run's word keeps its radius rounded down to eleven bits and its
    /// coefficients' exponent, and the mantissas over that exponent give the
    /// coefficients back to f32's rounding, wherever in f64's range they are.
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
        // A radius at or past one is kept just under it, and one closed is a
        // word of zero.
        assert_eq!(radius(word(1.0)), radius(word(5.0)));
        assert!(radius(word(1.0)) < 1.0 && radius(word(1.0)) > 0.999);
        assert_eq!(word(0.0), 0);
        // Rounding down keeps the order, which the lookup's early exit needs.
        let radii = [1e-9, 1.0001e-9, 1.001e-9, 2e-9, 3.9e-9, 4e-9];
        for pair in radii.windows(2) {
            assert!(radius(word(pair[0])) <= radius(word(pair[1])));
        }
    }

    /// Coefficients past f64's range, or a largest one below its normal range,
    /// close the run rather than reach the table, and so does a radius below
    /// it; a run of ordinary size stays open.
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

    /// A reference of made-up `values`, with its table built for `max_delta`.
    fn synthetic(values: &[[f64; 2]], max_delta: f64) -> ReferenceOrbit {
        let values: Vec<OrbitValue> = values.iter().map(|&v| split_pair(v)).collect();
        let budget = values.len();
        ReferenceOrbit::of(
            &complex_from_f64(0.0, 0.0, 64),
            values,
            4.0,
            (Ended::Cycled(budget), None),
            budget,
        )
        .with_bla(max_delta)
    }

    /// Every pass of a loop, kept.
    struct Passes(Vec<Pass>);

    impl Tally for Passes {
        fn pass(&mut self, pass: &Pass) {
            self.0.push(*pass);
        }
    }

    /// A run can fold an exponent of hundreds into the scale, and leave it
    /// further below where the pixel started than `scale_by` carries `d`:
    /// past `Z = 2^-100` and then three of `-½`, a run of four maps `δ` to
    /// `-2^-99·δ` and has no `δc` term at all, so `δ` falls to 2^-229 against
    /// a `δc` of 2^-130. The steps after need `δc` whole, and get it from
    /// `rescaled_step`: with `d` saturated at 2^60 they landed at 1.5·2^-169,
    /// 2^39 short of 1.5·2^-130.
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
        let mut passes = Passes(Vec::new());
        iterate_tallied(&orbit, [1.0, 0.0], -130, 7, 4.0, &mut passes, None);
        let strides: Vec<_> = passes
            .0
            .iter()
            .map(|p| (p.m, p.stride, p.rescaled, p.d_holds))
            .collect();
        assert_eq!(
            strides,
            [
                (0, 1, false, true),
                (1, 4, false, true),
                (5, 1, true, false),
                (6, 1, false, true)
            ]
        );
        let ([w, _], k) = passes.0[3].after;
        assert_eq!(w as f64 * 2f64.powi(k), 1.5 * 2f64.powi(-130));
        // A d0 of zero is zero at any scale, and never sends a pass there.
        let mut passes = Passes(Vec::new());
        iterate_tallied(&orbit, [0.0, 0.0], -130, 7, 4.0, &mut passes, None);
        assert!(passes.0.iter().all(|p| p.d_holds));
    }

    /// A run whose coefficients pass f32's range many times over applies
    /// where the exact loop would agree, folding its exponent into the scale:
    /// along an orbit that grows by 3.8 a step, a run of 32 multiplies by
    /// 3.8^32 ≈ 4e18, where a cap on the coefficients at 1e12 used to close it.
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

    /// The table starts at index 1, where every level's first run begins: a
    /// pixel starting out, or just rebased, takes one exact step and then the
    /// longest run that holds, rather than climbing through runs of 2, 4, 8.
    /// No run starts at index 0, whose radius is zero, nor at an even index.
    #[test]
    fn every_level_starts_one_past_the_critical_point() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        let table = &orbit.bla;
        let k = scale_exponent_for(1e-24);
        let (stride, ..) = table.lookup(1, 0.25, k, usize::MAX).unwrap();
        assert_eq!(stride, 2 << (table.levels() - 1));
        assert!(table.lookup(0, 0.25, k, usize::MAX).is_none());
        assert!(table.lookup(2, 0.25, k, usize::MAX).is_none());
        // One past a multiple of 4 starts runs of 2 and 4 but no longer.
        assert_eq!(table.lookup(5, 0.25, k, usize::MAX).unwrap().0, 4);
        // A w of zero takes no run whose radius squared is past f32's normal
        // range, as the GPU, which flushes that square, takes none: on a scale
        // of 2^70 every radius here is below 2^-63.
        assert!(table.lookup(1, 0.0, 70, usize::MAX).is_none());
        assert!(table.lookup(1, 0.0, k, usize::MAX).is_some());
    }

    /// The counting tally sees every pass, and merges add up.
    #[test]
    fn a_tally_counts_every_pass_of_the_loop() {
        let orbit = make_orbit(-0.75, 0.1, 1000, 1e-24);
        let (dc_re, dc_im) = (5e-25, 3e-25);
        let k = scale_exponent_for(1e-24);
        let unscale = 2f64.powi(-k);
        let d = [(dc_re * unscale) as f32, (dc_im * unscale) as f32];
        let tally = tally_perturbation(&orbit, d, k, 1000, 4.0, None);
        let covered: u64 = tally.runs.iter().enumerate().map(|(j, &n)| n << j).sum();
        let runs: u64 = tally.runs.iter().sum();
        assert_eq!(tally.pixels, 1);
        assert_eq!(tally.iterations, iterate_perturbation(&orbit, d, k, 1000, 4.0).1 as u64);
        assert_eq!(covered + tally.passes - runs, tally.iterations);
        assert!(runs > 0 && tally.lookups >= runs);
        let twice = tally.merge(&tally);
        assert_eq!(
            (twice.pixels, twice.passes, twice.runs),
            (2, 2 * tally.passes, tally.runs.map(|n| 2 * n))
        );
        assert_eq!((twice.rebases, twice.rescaled), (2 * tally.rebases, 2 * tally.rescaled));
    }

    #[test]
    fn non_escaping_orbit_pixel_enters_fallback() {
        let orbit = make_orbit(-0.5, 0.0, 50, 0.1);
        assert_eq!(orbit.escape_iteration(), 50, "Reference should not escape");

        let dc_re = 0.06;
        let dc_im = 0.06;

        let (_, pert_iter) = iterate(&orbit, dc_re, dc_im, 0.1, 50, 4.0);
        let (_, direct_iter) = direct_iterate(-0.5 + dc_re, dc_im, 50, 4.0);

        assert_eq!(
            pert_iter, direct_iter,
            "Fallback: pert={pert_iter}, direct={direct_iter}"
        );
    }

    #[test]
    fn max_iterations_larger_than_orbit() {
        let orbit = make_orbit(-0.5, 0.0, 50, 0.01);
        assert_eq!(orbit.escape_iteration(), 50);

        let dc_re = 0.001;
        let dc_im = 0.001;

        let (_, pert_iter) = iterate(&orbit, dc_re, dc_im, 0.01, 100, 4.0);
        let (_, direct_iter) = direct_iterate(-0.5 + dc_re, dc_im, 100, 4.0);

        assert_eq!(
            pert_iter, direct_iter,
            "Extended max_iter: pert={pert_iter}, direct={direct_iter}"
        );
    }

    #[test]
    fn different_bailout_values() {
        let orbit = compute_reference_orbit(&complex_from_f64(0.3, 0.5, 128), 200, 65536.0, 0.01);

        for bailout in [4.0, 16.0, 256.0, 65536.0] {
            let (_, pert_iter) = iterate(&orbit, 0.0, 0.0, 0.01, 200, bailout);
            let (_, direct_iter) = direct_iterate(0.3, 0.5, 200, bailout as f64);

            assert_eq!(
                pert_iter, direct_iter,
                "Bailout {bailout}: pert={pert_iter}, direct={direct_iter}"
            );
        }
    }

    #[test]
    fn bla_grid_matches_exact_loop_at_deep_zoom() {
        let max_iterations = 2000;
        let max_delta = 3e-20;
        let orbit = make_orbit(-0.6748093390464783, -0.4372471585273743, max_iterations, max_delta);

        assert_runs_change_no_count(&orbit, max_delta, max_iterations);
    }

    /// The orbit as the loop computed it before it watched for cycles: every
    /// value in high precision, to the end of the budget.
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

    /// An orbit carried on to a larger budget is the one computing it at that
    /// budget gives, value for value and table entry for table entry, however
    /// the shorter one ended: cut short by the budget (here, near the
    /// cardioid's cusp, still crawling in at 2000; and late-escaping Seahorse
    /// Valley, which escapes once carried past 3088), closed onto an exact
    /// cycle, or escaped already — which shares its values rather than
    /// copying them.
    #[test]
    fn an_extended_orbit_is_the_one_computed_at_the_larger_budget() {
        for (re, im, precision, kind) in [
            (0.2499, 0.0, 400, "ran"),
            (-0.743643887037151, 0.131825904205330, 200, "ran"),
            (-1.754877666246693, 0.0, 90, "cycled"),
            (0.5, 0.5, 200, "escaped"),
        ] {
            let center = complex_from_f64(re, im, precision);
            let short = compute_reference_orbit(&center, 2000, 65536.0, 1e-20);
            assert_eq!(short.ended_kind(), kind, "{re}+{im}i");
            // Extended twice over, as a budget raised step by step is.
            let extend = |orbit: &ReferenceOrbit, budget| orbit.extended(budget, None).unwrap().with_bla(1e-20);
            let extended = extend(&extend(&short, 5000), 9000);
            let computed = compute_reference_orbit(&center, 9000, 65536.0, 1e-20);
            assert_eq!(bits(&extended.values), bits(&computed.values), "{re}+{im}i");
            assert_eq!(
                (extended.escape_iteration(), extended.computed_max_iterations),
                (computed.escape_iteration(), computed.computed_max_iterations)
            );
            assert_eq!(extended.settling, computed.settling);
            assert_eq!(extended.ended_kind(), computed.ended_kind());
            let table = |t: &BlaTable| (bits(&t.coefficients), t.radii.clone(), t.level0, t.levels, t.max_delta);
            assert_eq!(table(&extended.bla), table(&computed.bla), "{re}+{im}i");
            if kind == "escaped" {
                assert!(Arc::ptr_eq(&extended.values, &short.values));
                // For a wider view, the table is rebuilt around the same values.
                let wider = short.extended(9000, None).unwrap().with_bla(1e-10);
                assert!(Arc::ptr_eq(&wider.values, &short.values));
                let rebuilt = compute_reference_orbit(&center, 9000, 65536.0, 1e-10);
                assert_eq!(table(&wider.bla), table(&rebuilt.bla));
            }
        }
        // A smaller budget is no change.
        let orbit = make_orbit(0.2499, 0.0, 300, 1e-20);
        assert_eq!(orbit.extended(100, None).unwrap().computed_max_iterations, 300);
    }

    /// Every orbit computation a search makes gives up once cancelled —
    /// part way, not only before it starts — and one nothing cancels gives
    /// what it always did.
    #[test]
    fn a_cancelled_orbit_gives_nothing() {
        // Near the cusp, crawling in for the whole budget, so every
        // computation would run to the end.
        let center = complex_from_f64(0.2499, 0.0, 400);
        let cancel = Cancel::new();
        let budget = 4 * CANCEL_STEPS;
        let orbit = compute_orbit(&center, budget, 65536.0, Some(&cancel)).unwrap();
        assert_eq!(
            orbit.values,
            compute_reference_orbit(&center, budget, 65536.0, 1e-20).values
        );
        assert_eq!(
            test_orbit_hp_cancellable(&center, budget, 65536.0, Some(&cancel)),
            Ok(test_orbit_hp(&center, budget, 65536.0))
        );
        let short = compute_reference_orbit(&center, CANCEL_STEPS + 1, 65536.0, 1e-20);
        assert_eq!(short.ended_kind(), "ran");

        cancel.cancel();
        assert!(compute_orbit(&center, budget, 65536.0, Some(&cancel)).is_err());
        assert!(test_orbit_hp_cancellable(&center, budget, 65536.0, Some(&cancel)).is_err());
        assert!(short.extended(budget, Some(&cancel)).is_err());
        // Carried on part way: the flag is seen at the next multiple of the
        // interval, the values up to it computed.
        let Ended::Ran(running) = &short.ended else {
            unreachable!("checked above")
        };
        let mut values = short.values.to_vec();
        assert!(Running::clone(running).run(&mut values, budget, Some(&cancel)).is_err());
        assert_eq!(values.len(), 2 * CANCEL_STEPS);
    }

    /// An orbit found cycling is filled in with exactly the values computing
    /// them would have given — and so the same table and detail profile —
    /// whether it settles at once or crawls in, at any precision; one that
    /// escapes is untouched.
    #[test]
    fn a_cycling_orbit_is_filled_in_exactly() {
        let max_iterations = 30_000;
        let cases = [
            // `deep_interior`'s centre, at its own precision: the airship's
            // nucleus, superattracting, so the cycle settles in a few steps.
            (-1.754877666246693, 0.0, 90, false),
            // Near the main cardioid's edge, where it crawls in: the multiplier
            // is 0.98, and the repeat comes only after tens of thousands.
            (0.2499, 0.0, 400, false),
            (-1.2, 0.0, 1060, false),
            (-0.11, 0.67, 400, false),
            // Escaping at once, escaping late, and on the boundary at i, whose
            // orbit is preperiodic.
            (0.5, 0.5, 200, true),
            (-0.743643887037151, 0.131825904205330, 200, true),
            (0.0, 1.0, 400, false),
        ];
        for (re, im, precision, escapes) in cases {
            let center = complex_from_f64(re, im, precision);
            let orbit = compute_reference_orbit(&center, max_iterations, 65536.0, 1e-20);
            let (values, escape) = every_value(&center, max_iterations, 65536.0);
            assert_eq!(escape < max_iterations, escapes, "{re}+{im}i escapes at {escape}");
            assert_eq!(bits(&orbit.values), bits(&values), "{re}+{im}i at {precision} bits");
            assert_eq!(orbit.escape_iteration(), escape);
            assert_eq!(test_orbit_hp(&center, max_iterations, 65536.0), escape);

            let table = BlaTable::build(&values, 1e-20);
            assert_eq!((orbit.bla.levels, orbit.bla.level0), (table.levels, table.level0));
            assert_eq!(bits(&orbit.bla.coefficients), bits(&table.coefficients));
            assert_eq!(orbit.bla.radii, table.radii);
            let profile = |v: &[OrbitValue]| {
                let p = DetailProfile::new(v);
                (
                    p.ends.iter().map(|d| d.to_bits()).collect::<Vec<_>>(),
                    p.reached.to_bits(),
                )
            };
            assert_eq!(profile(&orbit.values), profile(&values));
        }
    }

    /// A bailout past what fixed point holds iterates in dashu, and the cycle
    /// is found and filled in there too, exactly as computing it would.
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
            assert_eq!(test_orbit_hp(&center, 5000, bailout), escape);
        }
    }

    #[test]
    fn recurrence_finds_the_period_once_inside_the_cycle() {
        let value = |v: f64| complex_from_f64(v, 0.0, 64);
        // 9, 8, 7, then 1, 2, 3 for ever: period three, entered at index 3.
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

    /// Past f64's range an orbit has escaped whatever the bailout says, so an
    /// infinite or NaN one ends it there rather than squaring on until the
    /// high-precision exponent overflows, which panics.
    #[test]
    fn an_orbit_past_f64s_range_escapes_whatever_the_bailout() {
        let center = complex_from_f64(0.5, 0.5, 128);
        for bailout in [f32::INFINITY, f32::NAN] {
            let orbit = compute_reference_orbit(&center, 1000, bailout, 1e-20);
            assert!(orbit.escape_iteration() < 20, "{bailout}: {}", orbit.escape_iteration());
            assert_eq!(test_orbit_hp(&center, 1000, bailout), orbit.escape_iteration());
        }
    }

    /// A budget far past any view's is an upper bound, not a size: an orbit
    /// that escapes at once neither reserves it nor aborts trying to.
    #[test]
    fn a_huge_budget_reserves_no_more_than_the_ceiling() {
        let orbit = compute_reference_orbit(&complex_from_f64(3.0, 0.0, 64), usize::MAX / 2, 4.0, 1e-20);
        assert_eq!(orbit.escape_iteration(), 1);
        assert!(orbit.values.capacity() <= crate::mandelbrot::MAX_ITERATIONS);
    }
}
