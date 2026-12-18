use std::sync::{Arc, OnceLock};

use dashu::complex::CBig;
use dashu::float::FBig;

/// Lift an f64 pair into a complex value carrying a precision cap.
pub fn complex_from_f64(re: f64, im: f64, precision: usize) -> CBig {
    let lift = |v: f64| FBig::try_from(v).unwrap().with_precision(precision).value();
    CBig::from_parts(lift(re), lift(im))
}

/// Both parts as f64. Reads the `Repr`s directly, so this costs the same single
/// significand clone per part as `FBig::to_f64` would.
pub(crate) fn to_f64_parts(z: &CBig) -> [f64; 2] {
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

/// `2^exponent` for `-1022..=1023`. Multiplying by it is exact in f64, so an
/// f32 value rounds once, on the way back — where the shader's `ldexp` rounds.
fn pow2(exponent: i32) -> f64 {
    f64::from_bits(((exponent + 1023) as u64) << 52)
}

fn split(v: f64) -> (f32, f32) {
    if v == 0.0 || !v.is_finite() {
        return (0.0, 0.0);
    }
    let exponent = v.abs().log2().floor() as i32;
    let mantissa = v / pow2(exponent.clamp(-1020, 1020));
    (mantissa as f32, exponent as f32)
}

fn split_pair([re, im]: [f64; 2]) -> OrbitValue {
    let ((re_m, re_e), (im_m, im_e)) = (split(re), split(im));
    [re_m, re_e, im_m, im_e]
}

/// Reassembled as f64. Exact: an f32 mantissa and a power of two both land in
/// f64 without rounding.
fn unsplit(v: OrbitValue) -> [f64; 2] {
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
    pub escape_iteration: usize,
    /// The `max_iterations` this orbit was computed with, so an orbit that
    /// escaped early is not recomputed for no gain.
    pub(crate) computed_max_iterations: usize,
    pub bla: BlaTable,
    /// [`derivative_profile`] of `values`, built the first time the steered
    /// zoom asks and shared like the values it is derived from.
    detail_profile: Arc<OnceLock<Vec<f64>>>,
}

impl ReferenceOrbit {
    /// The same orbit with its table rebuilt for a view whose `|δc|` reaches
    /// `max_delta`. Shares the values, and with them the GPU's copy of them.
    pub(crate) fn with_bla(&self, max_delta: f64) -> Self {
        Self {
            center: self.center.clone(),
            values: self.values.clone(),
            escape_iteration: self.escape_iteration,
            computed_max_iterations: self.computed_max_iterations,
            bla: BlaTable::build(&self.values, max_delta),
            detail_profile: self.detail_profile.clone(),
        }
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
        let profile = self.detail_profile.get_or_init(|| derivative_profile(&self.values));
        // Non-decreasing, so this is the first index the sequential walk would
        // have stopped at.
        let fired = profile.partition_point(|&reached| reached <= target);
        if fired < profile.len() {
            return DetailIterations::Sufficient(fired + 1);
        }
        verdict(
            target,
            profile.last().copied().unwrap_or(f64::NEG_INFINITY),
            (self.escape_iteration < self.computed_max_iterations).then_some(self.escape_iteration),
            self.values.len(),
        )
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

/// [`Derivative::step`]'s answer after every value of `values`, ending early at
/// the first infinite one.
fn derivative_profile(values: &[OrbitValue]) -> Vec<f64> {
    let mut derivative = Derivative::new();
    let mut profile = Vec::with_capacity(values.len());
    for &value in values {
        let reached = derivative.step(unsplit(value));
        profile.push(reached);
        if reached.is_infinite() {
            break;
        }
    }
    profile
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
    for (n, z) in orbit_f64(c[0], c[1]).enumerate() {
        if n > 0 && norm_sqr_f64(z) > bailout as f64 {
            return verdict(target, derivative.reached, Some(n), n);
        }
        if n == max_iterations {
            break;
        }
        if derivative.step(z) > target {
            return DetailIterations::Sufficient(n + 1);
        }
    }
    verdict(target, derivative.reached, None, max_iterations)
}

/// What to conclude when an orbit of `length` values ended without its
/// derivative reaching `target`, having got as far as `reached`. `escaped_at`
/// is the iteration it left the set, if it did.
fn verdict(target: f64, reached: f64, escaped_at: Option<usize>, length: usize) -> DetailIterations {
    // An orbit that left the set bounds its view on its own: it did not run
    // out of budget, it ended, and nothing near it outlives it.
    if let Some(n) = escaped_at {
        return DetailIterations::Sufficient(n);
    }
    // A derivative this small after a whole orbit was not merely cut short:
    // the parameter is on a superattracting cycle, where `Z_p` is zero and
    // `D` cannot grow, so the view is descending into solid interior.
    if reached < 24.0 {
        return DetailIterations::Bounded;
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
    /// The orbit ended while the derivative was still climbing, so the view needs
    /// more iterations than the reference was computed with. Carries an estimate
    /// of how many, extrapolated from how far the derivative got.
    Truncated(usize),
    /// The derivative never grew at all, so the reference is on a
    /// superattracting cycle and the view is heading into solid interior. No
    /// iteration count helps.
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
/// Both renderers iterate in f32, so `f32::EPSILON` is the bound they are
/// nominally allowed — but it costs more than it buys. At a zoom of 1e-10 it
/// moves 8.7% of a frame against a 7.0% floor from nudging the pixel by one
/// ulp, where this bound moves none, and it returns under a tenth of the render
/// time. Deeper in, the two land within noise of each other.
const EPSILON: f64 = f64::EPSILON;

/// One bivariate linear approximation, as it is composed. Over a run of
/// reference iterations it maps `δ ↦ a·δ + b·δc`, dropping the `δ²` term of the
/// exact recurrence, and holds only while `|δ| < r` — the radius below which
/// that term stays under the rounding of the linear one. Composed in f64 and
/// stored as f32, which costs nothing at render time.
#[derive(Clone, Copy, Debug)]
struct Bla {
    a: [f64; 2],
    b: [f64; 2],
    r: f64,
}

/// Zhuoran's bivariate linear approximation, in place of series approximation.
///
/// Level `l` covers `2 << l` iterations and its entry `i` starts at reference
/// index `i << (l + 1)`, so a run can only begin where the index is a multiple
/// of its stride. Levels are built by merging adjacent pairs, which keeps the
/// whole table under `n` entries.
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
    /// the shader binds.
    coefficients: Vec<[f32; 4]>,
    radii: Vec<f32>,
    /// Entries in level 0, the runs of two. Every level above holds half of the
    /// one below, so this and `levels` walk the whole table — no offset array,
    /// and the CPU and the shader index it the same way.
    level0: usize,
    levels: usize,
    /// The `|δc|` bound the radii were derived against.
    pub(crate) max_delta: f64,
}

/// The largest coefficient a usable run may have.
///
/// Both loops apply a run in f32, to a correction kept within 1e6 of one, and
/// then square the result to test it. A coefficient past this can push that
/// square past f32's range — and past 1e38 it is infinite to begin with — so
/// the run is unusable however valid its radius says it is. Deep views are
/// where such runs turn up: at 1e-100 the longest are around 1e100.
const MAX_COEFFICIENT: f64 = 1e12;

/// `bla` as both loops can use it: with its radius closed when its
/// coefficients are too large for f32 ([`MAX_COEFFICIENT`]), or when the
/// radius itself would be an f32 subnormal — which the GPU flushes to zero, so
/// the CPU has to as well for the two to take the same runs. Applied before a
/// run is merged, so every run built from an unusable one is unusable too and
/// merging still never widens a radius.
fn usable(bla: Bla) -> Bla {
    let fits = bla.a.iter().chain(&bla.b).all(|c| c.abs() <= MAX_COEFFICIENT);
    let normal = (bla.r as f32).is_normal();
    Bla {
        r: if fits && normal { bla.r } else { 0.0 },
        ..bla
    }
}

fn cmul(p: [f64; 2], q: [f64; 2]) -> [f64; 2] {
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
    } else {
        f64::INFINITY
    };
    let ab = cmul(y.a, x.b);
    Bla {
        a: cmul(y.a, x.a),
        b: [ab[0] + y.b[0], ab[1] + y.b[1]],
        r: x.r.min(pulled),
    }
}

impl BlaTable {
    pub(crate) fn build(values: &[OrbitValue], max_delta: f64) -> Self {
        // A single step maps index `i` to `i + 1`, so the last value has no
        // run of its own.
        let n = values.len().saturating_sub(1);
        let mut level: Vec<Bla> = values[..n]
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

        let mut coefficients: Vec<[f32; 4]> = Vec::with_capacity(n);
        let mut radii: Vec<f32> = Vec::with_capacity(n);
        let mut level0 = 0;
        let mut levels = 0;
        loop {
            // An odd trailing entry has no partner and simply stops here.
            let merged: Vec<Bla> = level
                .as_chunks::<2>()
                .0
                .iter()
                .map(|p| usable(merge(&p[0], &p[1], max_delta)))
                .collect();
            // Once the pull-back has closed every radius the level is dead,
            // and so is every level above it. A table that dies at its first
            // level is empty, which is the usual case above a zoom of ~1e-16.
            if merged.iter().all(|bla| bla.r == 0.0) {
                break;
            }
            // A closed run is never applied, so its coefficients are not kept:
            // they may be the ones f32 could not hold.
            coefficients.extend(merged.iter().map(|e| {
                if e.r > 0.0 {
                    [e.a[0] as f32, e.a[1] as f32, e.b[0] as f32, e.b[1] as f32]
                } else {
                    [0.0; 4]
                }
            }));
            radii.extend(merged.iter().map(|e| e.r as f32));
            if levels == 0 {
                level0 = merged.len();
            }
            levels += 1;
            level = merged;
        }

        BlaTable {
            coefficients,
            radii,
            level0,
            levels,
            max_delta,
        }
    }

    /// The longest run available from reference index `m` for a scaled
    /// correction of `w_norm_sq = |w|²`, capped at `max_stride`. Merging only
    /// ever shrinks a radius, so the first level that fails ends the search.
    /// This is `bla_lookup` in `perturbation.wgsl`, step for step.
    fn lookup(&self, m: usize, w_norm_sq: f32, k: i32, max_stride: usize) -> Option<(usize, [f32; 4])> {
        let mut found = None;
        let mut offset = 0;
        let mut count = self.level0;
        for level in 0..self.levels {
            let stride = 2usize << level;
            // A run starts only where the index is a multiple of its stride.
            if stride > max_stride || m & (stride - 1) != 0 {
                break;
            }
            let index = m >> (level + 1);
            if index >= count {
                break;
            }
            // The stored radius bounds |δ| = |S·w|, and the loop carries w, so
            // bring it into the same units.
            let r = scaled_radius(self.radii[offset + index], k);
            if w_norm_sq >= r * r {
                break;
            }
            found = Some((stride, self.coefficients[offset + index]));
            offset += count;
            count /= 2;
        }
        found
    }

    pub fn coefficients(&self) -> &[[f32; 4]] {
        &self.coefficients
    }

    pub fn radii(&self) -> &[f32] {
        &self.radii
    }

    pub fn level0(&self) -> usize {
        self.level0
    }

    pub fn levels(&self) -> usize {
        self.levels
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
/// infinity. The ceiling keeps a saturated value's square finite.
fn scale_by(v: f32, exponent: i32) -> f32 {
    (v as f64 * pow2(exponent.clamp(-149, 60))) as f32
}

/// A BLA radius in scaled units, `r/S`. Unlike [`scale_by`] this saturates the
/// *value*, not the exponent: at depth `-k` runs to hundreds, and clamping it
/// would shrink every radius by many orders. A radius past anything `w` can
/// reach just means the run always applies; the runs too long for f32 to apply
/// are closed in the table ([`MAX_COEFFICIENT`]), not here. `scaled_radius` in
/// `perturbation.wgsl` gives the same answer without f64, by working out the
/// result's exponent first.
fn scaled_radius(r: f32, k: i32) -> f32 {
    if r == 0.0 {
        return 0.0;
    }
    (r as f64 * pow2((-k).clamp(-1022, 1023))).min(1e18) as f32
}

/// HP orbit test — returns the iteration at which escape occurs (or max_iterations if none).
/// Slower than f64 but works at any zoom depth.
pub fn test_orbit_hp(c: &CBig, max_iterations: usize, bailout: f32) -> usize {
    let mut z = complex_from_f64(0.0, 0.0, c.precision());
    for i in 0..max_iterations {
        z = z.sqr() + c;
        if norm_sqr_f64(to_f64_parts(&z)) > bailout as f64 {
            return i + 1;
        }
    }
    max_iterations
}

/// Quick f64 orbit test — returns the iteration at which escape occurs (or max_iterations if none).
pub(crate) fn test_orbit_f64(c_re: f64, c_im: f64, max_iterations: usize, bailout: f64) -> usize {
    orbit_f64(c_re, c_im)
        .take(max_iterations)
        .position(|z| norm_sqr_f64(z) > bailout)
        .unwrap_or(max_iterations)
}

/// Whether a view centred on `center` is too deep for the direct f32 path, which
/// gives each pixel its own f32 `c`.
///
/// That holds up while adjacent pixels' `c` stay a margin apart in f32 — while
/// the pixel spacing stays some ulps of the centre's largest coordinate. The ulp
/// doubles with each power of two in |c|, so the threshold scales with it: a
/// fixed spacing left columns coinciding near |Re c| = 1.75, whose ulp of 1.19e-7
/// is wider than the 1e-7 the path used to switch at. The margin is the one 1e-7
/// leaves below |c| = 1, and 1e-7 stays the threshold there. Do not raise it: at
/// moderate zoom the direct shader is both faster and more correct.
pub(crate) fn needs_perturbation(zoom_x: f64, width: usize, center: [f64; 2]) -> bool {
    /// 1e-7 over the f32 ulp of [0.5, 1).
    const MARGIN_ULPS: f64 = 1e-7 / (f32::EPSILON as f64 / 2.0);
    let pixel_spacing = (2.0 * zoom_x) / width as f64;
    let magnitude = center[0].abs().max(center[1].abs());
    let ulp = if magnitude > 0.0 {
        (magnitude.log2().floor() - f32::MANTISSA_DIGITS as f64 + 1.0).exp2()
    } else {
        0.0
    };
    pixel_spacing < (MARGIN_ULPS * ulp).max(1e-7)
}

pub(crate) fn required_precision_bits(zoom_x: f64) -> usize {
    let log2_zoom = -(zoom_x.ln() / std::f64::consts::LN_2);
    (log2_zoom.max(0.0) as usize).saturating_add(64)
}

pub fn compute_reference_orbit(center: &CBig, max_iterations: usize, bailout: f32, max_delta: f64) -> ReferenceOrbit {
    let mut z = complex_from_f64(0.0, 0.0, center.precision());
    // One conversion per step serves both the stored value and the bailout test.
    let mut parts = [0.0, 0.0];

    let mut values = Vec::with_capacity(max_iterations);
    let mut escape_iteration = max_iterations;

    for i in 0..max_iterations {
        values.push(split_pair(parts));

        z = z.sqr() + center;
        parts = to_f64_parts(&z);

        if norm_sqr_f64(parts) > bailout as f64 {
            values.push(split_pair(parts));
            escape_iteration = i + 1;
            break;
        }
    }

    ReferenceOrbit {
        center: center.clone(),
        bla: BlaTable::build(&values, max_delta),
        values: Arc::new(values),
        escape_iteration,
        computed_max_iterations: max_iterations,
        detail_profile: Arc::default(),
    }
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
pub(crate) fn iterate_perturbation(
    orbit: &ReferenceOrbit,
    d: [f32; 2],
    scale_exponent: i32,
    max_iterations: usize,
    bailout: f32,
) -> (f32, usize) {
    let values = &orbit.values;
    let orbit_len = values.len();
    // Rebasing restarts at Z_0 and immediately needs Z_1, so a usable reference
    // is at least two entries long.
    if orbit_len < 2 {
        return (0.0, max_iterations);
    }

    // |Z| is bounded by the bailout, so its exponent needs no ceiling; a value
    // far below f32's range underflows to zero, which is the right answer here.
    let reference_at = |i: usize| {
        let z = values[i];
        [
            scale_by(z[0], (z[1] as i32).max(-149)),
            scale_by(z[2], (z[3] as i32).max(-149)),
        ]
    };
    // Z/S. It only matters where it is of order one — the only place a rebase
    // can fire — so saturating further out gives the same answer.
    let over_scale = |i: usize, k: i32| {
        let z = values[i];
        [scale_by(z[0], z[1] as i32 - k), scale_by(z[2], z[3] as i32 - k)]
    };

    let (mut d_re, mut d_im) = (d[0], d[1]);
    let (mut w_re, mut w_im) = (0.0f32, 0.0f32);
    let mut k = scale_exponent;
    let (mut m, mut n) = (0usize, 0usize);
    // Both change only where they are written below, so neither is recomputed
    // per pass; Z(m) is the value the escape test already loaded.
    let mut s = scale_by(1.0, k);
    let mut z = reference_at(0);

    // Invariant: `m + 1 < orbit_len` on entry to each pass, so the indexing
    // below is in bounds. The rebase test at the foot of the loop restores it.
    while n < max_iterations {
        // A run must stop one short of the end so the escape test below still
        // has a reference value to read.
        let max_stride = (max_iterations - n).min(orbit_len - 1 - m);
        let skip = orbit.bla.lookup(m, w_re * w_re + w_im * w_im, k, max_stride);
        let stride = match skip {
            // δ(n+l) = a·δ(n) + b·δc. Both sides carry the same factor of S, so
            // this holds unchanged for w.
            Some((stride, c)) => {
                (w_re, w_im) = (
                    c[0] * w_re - c[1] * w_im + (c[2] * d_re - c[3] * d_im),
                    c[0] * w_im + c[1] * w_re + (c[2] * d_im + c[3] * d_re),
                );
                stride
            }
            // w(n+1) = 2·Z(n)·w(n) + S·w(n)² + d. The squared term underflows to
            // zero exactly where it stops mattering, so it needs no guard.
            None => {
                let (sq_re, sq_im) = (w_re * w_re - w_im * w_im, 2.0 * w_re * w_im);
                (w_re, w_im) = (
                    2.0 * (z[0] * w_re - z[1] * w_im) + s * sq_re + d_re,
                    2.0 * (z[0] * w_im + z[1] * w_re) + s * sq_im + d_im,
                );
                1
            }
        };
        n += stride;
        m += stride;

        // Escape is decided unscaled: Z is of order one there, and S·w is
        // either of order one too or so small that z = Z, which is the answer.
        z = reference_at(m);
        let (full_re, full_im) = (z[0] + s * w_re, z[1] + s * w_im);
        let norm_sq = full_re * full_re + full_im * full_im;
        if norm_sq > bailout {
            return (norm_sq, n);
        }

        // Rebasing is decided scaled, where both sides are of order S.
        let zs = over_scale(m, k);
        let (sum_re, sum_im) = (zs[0] + w_re, zs[1] + w_im);
        if m + 1 >= orbit_len || sum_re * sum_re + sum_im * sum_im < w_re * w_re + w_im * w_im {
            (w_re, w_im) = (sum_re, sum_im);
            m = 0;
            z = [0.0, 0.0];
        }

        // Keep |w| near one. |Z| is bounded, so this is rare.
        let mag_sq = w_re * w_re + w_im * w_im;
        if mag_sq > 1e12 || (mag_sq < 1e-12 && mag_sq > 0.0) {
            let shift = (mag_sq.log2() * 0.5).round() as i32;
            w_re = scale_by(w_re, -shift);
            w_im = scale_by(w_im, -shift);
            d_re = scale_by(d_re, -shift);
            d_im = scale_by(d_im, -shift);
            k += shift;
            s = scale_by(1.0, k);
        }
    }

    (0.0, max_iterations)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_orbit(center_re: f64, center_im: f64, max_iterations: usize, max_delta: f64) -> ReferenceOrbit {
        compute_reference_orbit(
            &complex_from_f64(center_re, center_im, 128),
            max_iterations,
            4.0,
            max_delta,
        )
    }

    /// The same orbit with approximation switched off, for A/B comparisons.
    fn without_bla(orbit: &ReferenceOrbit) -> ReferenceOrbit {
        ReferenceOrbit {
            bla: BlaTable::build(&[], orbit.bla.max_delta),
            ..orbit.clone()
        }
    }

    /// One table entry, found the way [`BlaTable::lookup`] finds it.
    fn entry(table: &BlaTable, level: usize, index: usize) -> (OrbitValue, f32) {
        let (mut offset, mut count) = (0usize, table.level0);
        for _ in 0..level {
            offset += count;
            count /= 2;
        }
        assert!(index < count, "level {level} holds only {count} entries");
        (table.coefficients[offset + index], table.radii[offset + index])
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

    #[test]
    fn bla_run_matches_exact_iteration() {
        // Radii are 2·ε·|Z|, so a run survives the pull-back through |δc| only
        // once the view is smaller than that — the regime perturbation is for.
        let max_delta = 1e-24;
        let orbit = make_orbit(-0.75, 0.1, 1000, max_delta);

        let level = 3usize;
        let stride = 2usize << level;
        assert!(orbit.bla.levels() > level, "orbit is too short for a level-{level} run");
        let m = stride;
        let (c, r) = entry(&orbit.bla, level, m >> (level + 1));
        assert!(r > 0.0, "run should have a usable radius");

        let (dc_re, dc_im) = (3e-25, 5e-25);
        let (start_re, start_im) = (r as f64 * 0.5, 0.0);
        let (mut d_re, mut d_im) = (start_re, start_im);
        for v in &orbit.values[m..m + stride] {
            let [z_re, z_im] = unsplit(*v);
            let a_re = 2.0 * z_re + d_re;
            let a_im = 2.0 * z_im + d_im;
            (d_re, d_im) = (a_re * d_re - a_im * d_im + dc_re, a_re * d_im + a_im * d_re + dc_im);
        }

        let a = [c[0] as f64, c[1] as f64];
        let b = [c[2] as f64, c[3] as f64];
        let ad = cmul(a, [start_re, start_im]);
        let bc = cmul(b, [dc_re, dc_im]);
        let error = (ad[0] + bc[0] - d_re).hypot(ad[1] + bc[1] - d_im);
        let exact = d_re.hypot(d_im);
        assert!(
            error < 1e-6 * exact,
            "linear run should track the exact one over {stride} iterations: error {error}, exact {exact}"
        );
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
            (0..table.levels())
                .rev()
                .find_map(|level| {
                    let stride = 2usize << level;
                    table.lookup(stride, 0.0, 0, stride).map(|(stride, _)| stride)
                })
                .unwrap_or(0)
        };
        // A narrower view leaves more room in the pull-back.
        let wide = longest(1e-10);
        let deep = longest(1e-20);
        assert!(deep > wide, "deeper zoom should skip further: wide={wide}, deep={deep}");
    }

    #[test]
    fn dc_zero_matches_reference_non_escaping() {
        let orbit = make_orbit(-0.5, 0.0, 100, 0.01);
        assert_eq!(orbit.escape_iteration, 100, "Reference should not escape");

        let (_, iterations) = iterate(&orbit, 0.0, 0.0, 0.01, 100, 4.0);
        assert_eq!(
            iterations, 100,
            "dc=0 with non-escaping reference should give max_iterations"
        );
    }

    #[test]
    fn dc_zero_matches_reference_escaping() {
        let orbit = make_orbit(0.3, 0.0, 100, 0.01);
        let ref_escape = orbit.escape_iteration;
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
        assert_eq!(orbit.escape_iteration, 200, "Reference should not escape");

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

    #[test]
    fn perturbation_step_by_step_matches_direct() {
        let center_re = -0.5;
        let center_im = 0.0;
        let orbit = make_orbit(center_re, center_im, 50, 0.01);

        let dc_re = 0.002;
        let dc_im = 0.003;
        let c_re = center_re + dc_re;
        let c_im = center_im + dc_im;

        let mut z_re = 0.0;
        let mut z_im = 0.0;
        let mut d_re = 0.0;
        let mut d_im = 0.0;

        for (n, v) in orbit.values.iter().enumerate().take(50) {
            let [ref_re, ref_im] = unsplit(*v);
            let full_re = ref_re + d_re;
            let full_im = ref_im + d_im;
            let err = ((full_re - z_re).powi(2) + (full_im - z_im).powi(2)).sqrt();
            let z_mag = (z_re * z_re + z_im * z_im).sqrt().max(1e-10);
            assert!(
                err / z_mag < 1e-6 || err < 1e-12,
                "Step {n}: Z+d=({full_re},{full_im}) vs z=({z_re},{z_im}), err={err}"
            );

            let new_d_re = 2.0 * (ref_re * d_re - ref_im * d_im) + d_re * d_re - d_im * d_im + dc_re;
            let new_d_im = 2.0 * (ref_re * d_im + ref_im * d_re) + 2.0 * d_re * d_im + dc_im;
            d_re = new_d_re;
            d_im = new_d_im;

            let new_z_re = z_re * z_re - z_im * z_im + c_re;
            z_im = 2.0 * z_re * z_im + c_im;
            z_re = new_z_re;
        }
    }

    #[test]
    fn escaping_orbit_stores_escaped_value() {
        let orbit = make_orbit(0.3, 0.0, 100, 0.01);
        assert!(orbit.escape_iteration < 100, "Reference should escape");
        assert_eq!(
            orbit.values.len(),
            orbit.escape_iteration + 1,
            "Orbit should store Z_0 through Z_escape"
        );
        let [re, im] = unsplit(orbit.values[orbit.escape_iteration]);
        assert!(re * re + im * im > 4.0, "Last orbit value should be escaped");
    }

    #[test]
    fn escaping_reference_non_escaping_pixel() {
        let orbit = make_orbit(0.3, 0.0, 200, 0.5);
        assert!(orbit.escape_iteration < 200, "Reference should escape");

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
            orbit.escape_iteration < 200,
            "Reference should escape (at {})",
            orbit.escape_iteration
        );
        assert_grid_matches_direct(&orbit, center_re, center_im, 11, 0.025, 200, 4.0);
    }

    #[test]
    fn grid_perturbation_vs_direct_large_dc() {
        // dc up to magnitude 1.0 — tests regime where delta dominates the reference
        let orbit = make_orbit(-0.5, 0.0, 200, 1.0);
        assert_eq!(orbit.escape_iteration, 200);
        assert_grid_matches_direct(&orbit, -0.5, 0.0, 16, 1.0, 200, 4.0);
    }

    #[test]
    fn bla_matches_exact_loop() {
        let max_delta = 1e-24;
        let orbit = make_orbit(-0.75, 0.1, 500, max_delta);
        let exact = without_bla(&orbit);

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
        let ref_escape = orbit.escape_iteration;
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

    #[test]
    fn needs_perturbation_threshold() {
        let origin = [0.0, 0.0];
        assert!(
            !needs_perturbation(1.0, 1920, origin),
            "Default zoom should not need perturbation"
        );
        assert!(
            !needs_perturbation(0.01, 1920, origin),
            "Moderate zoom should not need perturbation"
        );
        assert!(
            needs_perturbation(1e-7, 1920, origin),
            "Deep zoom should need perturbation"
        );
        assert!(
            needs_perturbation(1e-10, 1920, origin),
            "Very deep zoom should need perturbation"
        );
    }

    #[test]
    fn needs_perturbation_scales_with_the_ulp() {
        // A spacing of 1.1e-7 is wider than 1e-7, and so plenty below |c| = 1 ...
        let zoom = 1.1e-7 * 1920.0 / 2.0;
        assert!(!needs_perturbation(zoom, 1920, [-0.75, 0.1]));
        // ... but under one ulp at |Re c| = 1.75, where f32 steps by 1.19e-7.
        assert!(needs_perturbation(zoom, 1920, [-1.75, 0.0]));
    }

    /// At 1e-100 the longest runs' coefficients pass anything f32 can hold.
    /// Saturating the radius by value lets them through, so the table has to
    /// close them — this is the depth where every pixel went wrong when it
    /// did not.
    #[test]
    fn bla_grid_matches_exact_loop_at_1e_100() {
        let precision = 400;
        let center = complex_from_f64(0.0, 1.0, precision) + complex_from_f64(2.5e-101, 1.1e-101, precision);
        let max_delta = 2.0e-100;
        let orbit = compute_reference_orbit(&center, 8000, 65536.0, max_delta);
        let exact = without_bla(&orbit);
        assert!(orbit.bla.levels() > 0, "the table should have runs to test");
        assert!(
            orbit.bla.coefficients().iter().flatten().all(|c| c.is_finite()),
            "a usable table carries no infinite coefficients"
        );

        let grid = 16;
        for py in 0..grid {
            for px in 0..grid {
                let dc_re = (px as f64 / (grid - 1) as f64 * 2.0 - 1.0) * 1e-100;
                let dc_im = (py as f64 / (grid - 1) as f64 * 2.0 - 1.0) * 1e-100;
                let (_, with) = iterate(&orbit, dc_re, dc_im, 1e-100, 8000, 65536.0);
                let (_, without) = iterate(&exact, dc_re, dc_im, 1e-100, 8000, 65536.0);
                assert_eq!(with, without, "pixel ({px}, {py}) diverged from the exact loop");
            }
        }
    }

    /// The stored orbit and the f64 orbit of the same `c` answer the budget
    /// question the same way: the deep path reads its reference, the shallow
    /// one iterates the centre itself. To within a step: the stored orbit keeps
    /// 24-bit mantissas, so its derivative can cross the target one later.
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
                    (DetailIterations::Sufficient(a), DetailIterations::Sufficient(b))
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
        assert_eq!(detail((2.0, 2.0), 500, 3e-6), DetailIterations::Sufficient(escape));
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
            (wider.escape_iteration, wider.computed_max_iterations),
            (orbit.escape_iteration, 400)
        );
    }

    #[test]
    fn verdict_covers_every_ending() {
        assert_eq!(verdict(30.0, 10.0, Some(7), 8), DetailIterations::Sufficient(7));
        assert_eq!(verdict(30.0, 10.0, None, 100), DetailIterations::Bounded);
        // Halfway to the target after 100: about 200 in all.
        assert_eq!(verdict(60.0, 30.0, None, 100), DetailIterations::Truncated(200));
        // Never less than one more than was run.
        assert_eq!(verdict(25.0, 30.0, None, 100), DetailIterations::Truncated(101));
        // An estimate past anything representable doubles instead.
        assert_eq!(
            verdict(f64::INFINITY, 30.0, None, 100),
            DetailIterations::Truncated(200)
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
        let profile = derivative_profile(&values);
        assert_eq!(profile.len(), 3);
        assert_eq!(profile[2], f64::INFINITY);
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
        let entries: usize = (0..table.levels()).map(|level| table.level0() >> level).sum();
        assert_eq!(table.coefficients().len(), entries);
        assert_eq!(table.radii().len(), entries);
        // An index past a level's entries finds no run.
        assert!(table.lookup(2 * table.level0(), 0.0, 0, usize::MAX).is_none());
    }

    #[test]
    fn scaled_radius_saturates_the_value_not_the_exponent() {
        // At k = -200 a radius of 1e-40 is 1e-40 · 2^200 ≈ 1.6e20 in scaled units:
        // far past any |w|, so the run applies. Clamping the exponent at 100
        // instead made it 1.3e-10 and rejected it.
        assert_eq!(scaled_radius(1e-40, -200), 1e18);
        // In range it is exact.
        assert_eq!(scaled_radius(0.75, -3), 6.0);
        assert_eq!(scaled_radius(0.0, -900), 0.0);
    }

    #[test]
    fn non_escaping_orbit_pixel_enters_fallback() {
        let orbit = make_orbit(-0.5, 0.0, 50, 0.1);
        assert_eq!(orbit.escape_iteration, 50, "Reference should not escape");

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
        assert_eq!(orbit.escape_iteration, 50);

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
        let exact = without_bla(&orbit);

        let grid = 16;
        for py in 0..grid {
            for px in 0..grid {
                let dc_re = (px as f64 / (grid - 1) as f64 * 2.0 - 1.0) * max_delta;
                let dc_im = (py as f64 / (grid - 1) as f64 * 2.0 - 1.0) * max_delta;
                let (_, with) = iterate(&orbit, dc_re, dc_im, max_delta, max_iterations, 65536.0);
                let (_, without) = iterate(&exact, dc_re, dc_im, max_delta, max_iterations, 65536.0);
                assert_eq!(with, without, "pixel ({px}, {py}) diverged from the exact loop");
            }
        }
    }
}
