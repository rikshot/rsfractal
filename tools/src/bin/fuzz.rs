//! `fuzz [cases] [seed] [--seconds N]`: throws hostile states and API sequences
//! at the library and checks that nothing panics, hangs or draws garbage.
//!
//! Each case starts from a random dump — fields missing, out of range, of the
//! wrong type, or absurd, as a stale or hand-edited `state.json` can be — or
//! from the default view, then runs a random sequence of the calls the GUI,
//! the flight and the web app make: zooms and pans by extreme amounts, resizes
//! to nothing and to slivers, rotations, resets, probes, budget changes,
//! colouring edits — the histogram mapping, stripes and shading among them —,
//! small CPU renders, plain, anti-aliased and given up part way, the reference
//! work done as a job off the view and handed back — the GUI's deferred job,
//! and the web app's render on a copy of a view moved or resized meanwhile —
//! and references placed at a nucleus.
//! After every step it checks what the view promises:
//!
//! - the zoom lies within `MIN_ZOOM..=MAX_ZOOM` and the half-height follows it,
//! - the centre is finite, within `MAX_ZOOM` of the origin, and the f32 centre
//!   is the high-precision one's,
//! - a loaded state's settings are in the ranges `Mandelbrot::sanitize` gives,
//!   sanitising it again changes nothing, and its dump loads back as itself,
//! - the perturbation basis is finite once the reference is up to date, and
//!   a probe's answer finite,
//! - a reference job's answer is what the update on the view itself gives,
//!   and serves the view it was made for,
//! - a cancellable render left alone draws the plain render's frame, and the
//!   escape frame coloured, as the GPU's colour pass colours it, is the
//!   Smooth render,
//! - and every rendered pixel is opaque.
//!
//! Case `i` is seeded `seed + i`, so `fuzz 1 <seed>` replays one case alone,
//! and `FUZZ_LOG=1` prints its steps as they run. Panics and violations are
//! reported and the run goes on; a case past its time limit (30 s by default)
//! ends the run, since its thread cannot be stopped. A timeout counts only if
//! it repeats under `tools/perf_lock.py exclusive`: the limit is wall time.
//! Build it with `--release`.
use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::histogram::HistogramMode;
use rsfractal_mandelbrot::mandelbrot::{
    BAILOUT_RANGE, Coloring, DENSITY_RANGE, MAX_DIMENSION, MAX_ITERATIONS, MAX_ZOOM, MIN_ZOOM, Mandelbrot, Mapping,
    PERIOD_RANGE, PIXEL_CENTRE, Rendering,
};
use rsfractal_mandelbrot::perturbation::{complex_from_f64, to_f64_parts};
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};

/// Pixels a render in a case may cover, and the budget it may iterate to:
/// enough to reach every path, few enough that a case takes a second.
const MAX_PIXELS: usize = 4096;
const MAX_BUDGET: usize = 20_000;

/// Dumps that parsed and dumps serde rejected, for the summary: a fuzzer
/// whose dumps all fail to parse tests nothing past the parser.
static LOADED: AtomicUsize = AtomicUsize::new(0);
static REJECTED: AtomicUsize = AtomicUsize::new(0);

/// SplitMix64: small, seedable, and the same on every machine.
struct Rng(u64);

impl Rng {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn chance(&mut self, p: f64) -> bool {
        self.unit() < p
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }

    fn pick<T: Copy>(&mut self, items: &[T]) -> T {
        items[self.below(items.len())]
    }

    /// Mostly ordinary values in `-scale..scale`, and every so often one of
    /// the values code tends to forget.
    fn wild(&mut self, scale: f64) -> f64 {
        if self.chance(0.6) {
            (self.unit() * 2.0 - 1.0) * scale
        } else {
            self.pick(&[
                0.0,
                -0.0,
                1.0,
                -1.0,
                0.5,
                1e-300,
                -1e-310,
                1e-12,
                1e3,
                -1e7,
                1e40,
                -1e300,
                f64::MAX,
                f64::MIN_POSITIVE,
                f64::INFINITY,
                f64::NEG_INFINITY,
                f64::NAN,
            ])
        }
    }
}

/// One of `values`, or now and then a token the field cannot hold, which
/// serde has to reject rather than choke on.
fn json_value(rng: &mut Rng, values: &[&str]) -> String {
    // Past f32's range is invalid too, for the f32 fields: serde refuses it.
    let invalid = [
        "1e400",
        "1e39",
        "-1",
        "0.5",
        "18446744073709551616",
        "\"7\"",
        "null",
        "true",
        "[]",
        "{}",
    ];
    if rng.chance(0.01) {
        rng.pick(&invalid).to_string()
    } else {
        rng.pick(values).to_string()
    }
}

/// A high-precision centre in the dump's string form, or something posing as one.
fn json_centre(rng: &mut Rng) -> String {
    match rng.below(7) {
        0 => "null".into(),
        1 | 2 => {
            let (re, im) = (
                rng.pick(&[-0.75, 0.0, -2.0, 0.25, -1.754877666246693, 0.3]),
                rng.pick(&[0.0, 1.0, 0.1]),
            );
            let precision = rng.pick(&[1, 2, 53, 200, 1060, 5000, 200_000]);
            serde_json::to_string(&complex_from_f64(re, im, precision)).unwrap()
        }
        3 => {
            let e = rng.pick(&["-5000", "-1100", "1100", "99999999", "-99999999"]);
            format!("\"0.1@{e}+0.1@{}i\"", rng.pick(&["0", e]))
        }
        4 if rng.chance(0.2) => {
            format!(
                "\"{}\"",
                rng.pick(&["", "i", "+i", "0.1+", "1.0e5+0i", "inf+0i", "NaN", "0.1@+0i", "1+1"])
            )
        }
        5 if rng.chance(0.2) => rng.pick(&["5", "[]", "{}", "{\"re\": 1}", "true"]).into(),
        // More bits than the deepest zoom asks for, whose last is cut off.
        6 => format!("\"0.1{}1+0.1i\"", "0".repeat(rng.pick(&[1000, 1100, 1300]))),
        _ => "\"-0.10111110011+0.00100001101111i\"".into(),
    }
}

/// A dump with any field missing, wrong or absurd, and some it never had.
fn random_dump(rng: &mut Rng) -> String {
    let mut fields = Vec::new();
    let mut field = |rng: &mut Rng, name: &str, value: String| {
        if rng.chance(0.75) {
            fields.push(format!("\"{name}\": {value}"));
        }
    };
    let sizes = [
        "0",
        "1",
        "2",
        "3",
        "17",
        "64",
        "160",
        "640",
        "16384",
        "16385",
        "100000",
        "18446744073709551615",
    ];
    let v = json_value(rng, &sizes);
    field(rng, "width", v);
    let v = json_value(rng, &sizes);
    field(rng, "height", v);
    let pair = |rng: &mut Rng, values: &[&str]| {
        if rng.chance(0.99) {
            format!(
                "{{\"x\": {}, \"y\": {}}}",
                json_value(rng, values),
                json_value(rng, values)
            )
        } else {
            rng.pick(&["null", "[1, 2]", "{\"x\": 1}", "3"]).into()
        }
    };
    let coordinates = [
        "-0.5",
        "0",
        "-0",
        "-0.7436439",
        "0.25",
        "-2",
        "2.5",
        "1e3",
        "-1e4",
        "3e38",
        "-3.4e38",
    ];
    let v = pair(rng, &coordinates);
    field(rng, "position", v);
    let zooms = [
        "2", "1e-5", "1e-12", "1e-50", "1e-299", "1e-300", "1e-310", "1e3", "1e4", "0", "-1", "1e300",
    ];
    let v = pair(rng, &zooms);
    field(rng, "zoom", v);
    let v = json_value(rng, &["0", "0.5", "3.14159", "-3.2", "100", "1e10", "1e300", "-1e308"]);
    field(rng, "rotation", v);
    let v = json_value(rng, &["\"Smooth\"", "\"Fast\""]);
    field(rng, "rendering", v);
    let v = json_value(rng, &["\"LCH\"", "\"Palette\""]);
    field(rng, "coloring", v);
    let bailouts = [
        "65536", "4", "2", "0", "-1", "1e6", "1e18", "1e30", "3e38", "-3e38", "1e-45",
    ];
    let v = json_value(rng, &bailouts);
    field(rng, "bailout", v);
    let budgets = [
        "0",
        "1",
        "2",
        "16",
        "300",
        "1000",
        "4194304",
        "8388608",
        "1000000000000",
    ];
    let v = json_value(rng, &budgets);
    field(rng, "max_iterations", v);
    let v = json_value(
        rng,
        &[
            "0",
            "1",
            "256",
            "1000000000",
            "4611686018427387904",
            "18446744073709551615",
        ],
    );
    field(rng, "chunk_size", v);
    let v = json_value(rng, &["0", "1", "20", "1000000000"]);
    field(rng, "period_length", v);
    let v = json_value(
        rng,
        &["1", "0", "-0", "-1", "0.1", "5", "100", "1e-30", "3e38", "-3e38"],
    );
    field(rng, "exponent", v);
    let v = json_value(rng, &["0", "1", "2", "3", "11", "12", "1000"]);
    field(rng, "selected_palette", v);
    let v = json_value(rng, &["\"Budget\"", "\"Cyclic\"", "\"Linear\"", "\"Histogram\""]);
    field(rng, "mapping", v);
    let v = json_value(rng, &["\"Live\"", "\"Smoothed\"", "\"Frozen\""]);
    field(rng, "histogram", v);
    let bools = ["true", "false"];
    let reals = ["0", "-0", "0.5", "1", "-1", "7", "24", "400", "1e30", "-3e38", "1e-45"];
    let object = |rng: &mut Rng, fields: &[(&str, &[&str])]| {
        let mut parts = Vec::new();
        for (name, values) in fields {
            if rng.chance(0.8) {
                parts.push(format!("\"{name}\": {}", json_value(rng, values)));
            }
        }
        format!("{{{}}}", parts.join(", "))
    };
    let v = object(
        rng,
        &[
            ("enabled", &bools),
            ("density", &["0", "1", "5", "32", "33", "4294967295"]),
            ("blend", &reals),
            ("memory", &reals),
        ],
    );
    field(rng, "stripes", v);
    let v = object(
        rng,
        &[
            ("distance", &bools),
            ("relief", &bools),
            ("light_angle", &["45", "-1e-30", "360", "-720.5", "3e38"]),
            ("light_height", &reals),
            ("relief_strength", &reals),
            ("specular", &reals),
        ],
    );
    field(rng, "shading", v);
    let v = json_value(
        rng,
        &["1", "0", "-0", "-2", "1e-30", "0.0009", "0.125", "64", "65", "3e38"],
    );
    field(rng, "density", v);
    let v = json_value(
        rng,
        &["0", "-0", "0.5", "0.99999994", "1", "-0.25", "-1e-30", "7.5", "3e38"],
    );
    field(rng, "phase", v);
    let v = json_value(rng, &["0", "1", "64", "4194304", "4194305", "4294967295"]);
    field(rng, "period", v);
    let v = json_value(rng, &["true", "false"]);
    field(rng, "reverse", v);
    let v = json_value(rng, &["true", "false"]);
    field(rng, "antialiasing", v);
    let v = json_value(rng, &["0", "1", "16", "256", "257", "1000000000000"]);
    field(rng, "samples", v);
    let v = json_centre(rng);
    field(rng, "high_precision_position", v);
    // Fields from older versions, which a dump may still carry.
    let v = rng.pick(&["null", "[1, 2]", "\"x\"", "{\"re\": [1e300]}"]).to_string();
    field(rng, "reference_point", v);
    let v = rng.pick(&["[1e300, -1e300]", "null"]).to_string();
    field(rng, "reference_offset", v);
    let v = rng.pick(&["true", "1"]).to_string();
    field(rng, "perturbation_dirty", v);
    format!("{{{}}}", fields.join(", "))
}

/// What every view promises, whatever was done to it.
fn check_view(m: &Mandelbrot) -> Result<(), String> {
    let z = m.zoom;
    if !(MIN_ZOOM..=MAX_ZOOM).contains(&z.x) {
        return Err(format!("zoom {:e} out of range", z.x));
    }
    // A view no rows high is taken as one, as `Mandelbrot::set_zoom` takes it.
    if z.y != z.x * (m.height.max(1) as f64 / m.width.max(1) as f64) {
        return Err(format!("half-height {:e} does not follow half-width {:e}", z.y, z.x));
    }
    let p = m.position;
    if !(p.x.is_finite() && p.y.is_finite()) || p.x.abs() as f64 > MAX_ZOOM || p.y.abs() as f64 > MAX_ZOOM {
        return Err(format!("centre ({}, {}) out of range", p.x, p.y));
    }
    if let Some(hp) = &m.high_precision_position {
        let [re, im] = to_f64_parts(hp);
        if (re as f32, im as f32) != (p.x, p.y) {
            return Err(format!(
                "f32 centre ({}, {}) is not the high-precision ({re}, {im})",
                p.x, p.y
            ));
        }
    }
    Ok(())
}

/// The basis the renderers read is finite — once the reference is brought up
/// to date. Between a zoom and the update that follows it, a reference kept
/// from a view 1e250 times wider is legitimately out of f32's reach.
fn check_basis(m: &Mandelbrot) -> Result<(), String> {
    if m.active_orbit().is_some() {
        let b = m.perturbation_basis(m.width as f64, m.height as f64);
        if !b
            .d_step_x
            .iter()
            .chain(&b.d_step_y)
            .chain(&b.d_origin)
            .all(|v| v.is_finite())
        {
            return Err(format!("perturbation basis not finite: {b:?}"));
        }
    }
    Ok(())
}

/// What `sanitize` promises of a loaded state, besides the view's own.
fn check_loaded(m: &Mandelbrot) -> Result<(), String> {
    check_view(m)?;
    // Sanitising what is already sane changes nothing, and a dump of it
    // loads back as itself.
    let dump = serde_json::to_string(m).unwrap();
    let mut again = m.clone();
    again.sanitize();
    if serde_json::to_string(&again).unwrap() != dump {
        return Err("sanitising twice is not sanitising once".into());
    }
    match Mandelbrot::load_state(&dump) {
        Ok(reloaded) if serde_json::to_string(&reloaded).unwrap() == dump => {}
        _ => return Err(format!("{dump} does not load back as itself")),
    }
    if !(1..=MAX_DIMENSION).contains(&m.width) || !(1..=MAX_DIMENSION).contains(&m.height) {
        return Err(format!("size {}x{} out of range", m.width, m.height));
    }
    if !BAILOUT_RANGE.contains(&m.bailout) {
        return Err(format!("bailout {} out of range", m.bailout));
    }
    if !(m.exponent.is_finite() && m.exponent > 0.0) {
        return Err(format!("exponent {}", m.exponent));
    }
    if m.max_iterations > MAX_ITERATIONS
        || !(1..=MAX_DIMENSION * MAX_DIMENSION).contains(&m.chunk_size)
        || m.selected_palette >= m.palettes().len()
    {
        return Err(format!(
            "max_iterations {} chunk_size {} palette {}",
            m.max_iterations, m.chunk_size, m.selected_palette
        ));
    }
    if !(m.rotation.is_finite() && m.rotation.abs() <= std::f64::consts::PI) {
        return Err(format!("rotation {}", m.rotation));
    }
    check_colouring(m)?;
    if let Some(hp) = &m.high_precision_position
        && hp.precision() > 1060
    {
        return Err(format!("centre carries {} bits", hp.precision()));
    }
    Ok(())
}

/// What `sanitize` promises of the colouring and the anti-aliasing.
fn check_colouring(m: &Mandelbrot) -> Result<(), String> {
    if !DENSITY_RANGE.contains(&m.density)
        || !(0.0..1.0).contains(&m.phase)
        || !PERIOD_RANGE.contains(&m.period)
        || !(1..=MAX_SAMPLES).contains(&m.samples)
        || m.selected_palette >= m.palettes().len()
    {
        return Err(format!(
            "density {} phase {} period {} samples {} palette {}",
            m.density, m.phase, m.period, m.samples, m.selected_palette
        ));
    }
    let (stripes, shading) = (&m.stripes, &m.shading);
    if !STRIPE_DENSITY_RANGE.contains(&stripes.density)
        || !(0.0..=1.0).contains(&stripes.blend)
        || !STRIPE_MEMORY_RANGE.contains(&stripes.memory)
        || !(0.0..360.0).contains(&shading.light_angle)
        || !LIGHT_HEIGHT_RANGE.contains(&shading.light_height)
        || !(0.0..=1.0).contains(&shading.relief_strength)
        || !SPECULAR_RANGE.contains(&shading.specular)
    {
        return Err(format!("{stripes:?} {shading:?}"));
    }
    Ok(())
}

/// Shrinks `m` to at most [`MAX_PIXELS`], keeping its shape as near as whole
/// pixels allow, and its budget to [`MAX_BUDGET`].
fn affordable(m: &mut Mandelbrot) {
    let pixels = m.width * m.height;
    if pixels > MAX_PIXELS {
        let s = (MAX_PIXELS as f64 / pixels as f64).sqrt();
        let w = ((m.width as f64 * s) as usize).max(1);
        let h = (MAX_PIXELS / w).clamp(1, ((m.height as f64 * s) as usize).max(1));
        m.set_resolution(w, h);
    }
    m.max_iterations = m.max_iterations.min(MAX_BUDGET);
}

fn render(m: &Mandelbrot) -> Result<(), String> {
    let mut pixels = vec![0u8; m.width * m.height * 4];
    m.render(&mut pixels);
    opaque(m, &pixels)
}

fn opaque(m: &Mandelbrot, pixels: &[u8]) -> Result<(), String> {
    match pixels.chunks(4).position(|p| p[3] != 0xFF) {
        Some(i) => Err(format!(
            "pixel {i} of {}x{} is {:?}",
            m.width,
            m.height,
            &pixels[i * 4..][..4]
        )),
        None => Ok(()),
    }
}

/// One random step of what the GUI, the flight and the web app do to a view,
/// described for the log.
fn step(rng: &mut Rng, m: &mut Mandelbrot, other: &mut Mandelbrot) -> Result<String, String> {
    let small = |rng: &mut Rng| rng.pick(&[0usize, 1, 2, 3, 7, 33, 64, 640, 4096]);
    Ok(match rng.below(21) {
        0 | 1 => {
            let (fx, fy) = (rng.wild(1.0) + 0.5, rng.wild(1.0) + 0.5);
            let factor = if rng.chance(0.7) {
                rng.pick(&[0.5, 0.96, 1.04, 2.0, 1e-3, 1e3])
            } else {
                rng.wild(10.0)
            };
            m.zoom_toward(fx, fy, factor);
            format!("zoom_toward({fx}, {fy}, {factor})")
        }
        2 => {
            let offset = (rng.wild(1.0) * m.zoom.x, rng.wild(1.0) * m.zoom.x);
            let factor = rng.pick(&[1e-30, 1e-300, 1e30, 1e300, 0.96, f64::NAN, 0.0, -0.5]);
            m.zoom_toward_offset(offset, factor);
            format!("zoom_toward_offset({offset:?}, {factor})")
        }
        3 => {
            let (x, y, f) = (rng.wild(1e3) as f32, rng.wild(1e3) as f32, rng.wild(4.0) as f32);
            m.zoom(x, y, f);
            format!("zoom({x}, {y}, {f})")
        }
        4 | 5 => {
            let (dx, dy) = (rng.wild(1e3), rng.wild(1e3));
            m.pan(dx, dy);
            format!("pan({dx}, {dy})")
        }
        6 => {
            let (mut w, mut h) = (small(rng), small(rng));
            if w * h > MAX_PIXELS {
                (w, h) = if rng.chance(0.5) { (w, 1) } else { (1, h) };
            }
            m.set_resolution(w, h);
            format!("set_resolution({w}, {h})")
        }
        7 => {
            m.rotation = if rng.chance(0.8) {
                rng.wild(4.0)
            } else {
                rng.pick(&[1e10, -1e300, 0.0])
            };
            if !m.rotation.is_finite() {
                m.rotation = 0.0;
            }
            m.replace_reference();
            format!("rotation = {}", m.rotation)
        }
        8 => {
            m.reset_view();
            "reset_view()".into()
        }
        9 | 10 => {
            m.update_perturbation_state();
            check_basis(m)?;
            format!("update_perturbation_state() -> active {}", m.perturbation_active())
        }
        11 => {
            let width = rng.pick(&[0.0, 1.0, 64.0, 1920.0, f64::NAN]);
            let suggested = m.suggested_max_iterations(width, None);
            if suggested > MAX_ITERATIONS.max(m.max_iterations) {
                return Err(format!("suggested a budget of {suggested}"));
            }
            m.max_iterations = suggested.min(MAX_BUDGET);
            format!("max_iterations = suggested_max_iterations({width}) = {suggested}")
        }
        12 => {
            let grid = rng.pick(&[0, 1, 2, 5, 24]);
            let aim = (rng.wild(0.4), rng.wild(0.4));
            let probe = m.probe(grid, aim);
            if let Some(p) = probe
                && aim.0.is_finite()
                && aim.1.is_finite()
                && !(p.focus.0.is_finite() && p.focus.1.is_finite() && (0.0..=1.0).contains(&p.capped))
            {
                return Err(format!("probe({grid}, {aim:?}) gave {p:?}"));
            }
            format!("probe({grid}, {aim:?})")
        }
        13 => {
            // The web app's render: a copy of the view brought up to date on
            // the pool hands its reference back, with what its search found
            // out, to the view, which may have been moved or resized since;
            // the next render checks it against the view as it is by then.
            let mut job = m.clone();
            job.update_perturbation_state();
            let meanwhile = match rng.below(3) {
                0 => String::new(),
                1 => {
                    m.set_resolution(other.width, other.height);
                    format!(", set_resolution({}, {})", other.width, other.height)
                }
                _ => {
                    let (dx, dy) = (rng.wild(64.0), rng.wild(64.0));
                    m.pan(dx, dy);
                    format!(", pan({dx}, {dy})")
                }
            };
            m.update_high_precision_position();
            if let Some(update) = job.reference_update() {
                m.adopt_reference(update);
            }
            let mut next = m.clone();
            next.update_perturbation_state();
            check_basis(&next)?;
            format!("job: reference_update(){meanwhile}, adopt_reference()")
        }
        14 => {
            // A setting put past its range, which `sanitize` has to mend.
            match rng.below(5) {
                0 => m.bailout = rng.wild(1e6) as f32,
                1 => m.exponent = rng.wild(10.0) as f32,
                2 => m.max_iterations = rng.pick(&[0, 1, 5, 300, usize::MAX]),
                3 => m.chunk_size = rng.pick(&[0, 1, 1 << 20, 1 << 62, usize::MAX]),
                _ => m.period_length = rng.pick(&[0, 1, usize::MAX]),
            }
            m.sanitize();
            m.max_iterations = m.max_iterations.min(MAX_BUDGET);
            "edit a setting, sanitize()".into()
        }
        15 => {
            m.rendering = rng.pick(&[Rendering::Smooth, Rendering::Fast]);
            m.update_perturbation_state();
            check_basis(m)?;
            render(m)?;
            format!("render {}x{} {}", m.width, m.height, m.rendering)
        }
        16 => {
            // The panel's and the web form's colouring, and the cycling.
            let edit = match rng.below(12) {
                0 => {
                    m.mapping = rng.pick(&[Mapping::Budget, Mapping::Cyclic, Mapping::Linear, Mapping::Histogram]);
                    format!("mapping = {}", m.mapping)
                }
                8 => {
                    m.histogram = rng.pick(&[HistogramMode::Live, HistogramMode::Smoothed, HistogramMode::Frozen]);
                    format!("histogram = {}", m.histogram)
                }
                9 => {
                    let stripes = &mut m.stripes;
                    stripes.enabled = rng.chance(0.7);
                    stripes.density = rng.pick(&[0, 1, 5, 32, 33, u32::MAX]);
                    (stripes.blend, stripes.memory) = (rng.wild(2.0) as f32, rng.wild(1e3) as f32);
                    format!("stripes = {:?}", m.stripes)
                }
                10 => {
                    let shading = &mut m.shading;
                    (shading.distance, shading.relief) = (rng.chance(0.5), rng.chance(0.5));
                    shading.light_angle = rng.wild(1e3) as f32;
                    shading.light_height = rng.wild(10.0) as f32;
                    (shading.relief_strength, shading.specular) = (rng.wild(2.0) as f32, rng.wild(3.0) as f32);
                    format!("shading = {:?}", m.shading)
                }
                1 => {
                    m.density = rng.wild(64.0) as f32;
                    format!("density = {}", m.density)
                }
                2 => {
                    m.phase = rng.wild(2.0) as f32;
                    format!("phase = {}", m.phase)
                }
                3 => {
                    m.period = rng.pick(&[0, 1, 2, 3, 64, 1000, u32::MAX]);
                    format!("period = {}", m.period)
                }
                4 => {
                    m.reverse = !m.reverse;
                    format!("reverse = {}", m.reverse)
                }
                5 => {
                    m.selected_palette = rng.below(m.palettes().len() + 2);
                    format!("selected_palette = {}", m.selected_palette)
                }
                6 => {
                    m.coloring = rng.pick(&[Coloring::Palette, Coloring::LCH]);
                    format!("coloring = {}", m.coloring)
                }
                _ => {
                    // In range already, as the panel keeps the phase.
                    m.sanitize();
                    let cycles = rng.wild(3.0) as f32;
                    m.advance_phase(cycles);
                    if !(0.0..1.0).contains(&m.phase) {
                        return Err(format!("advance_phase({cycles}) left the phase at {}", m.phase));
                    }
                    format!("advance_phase({cycles})")
                }
            };
            m.sanitize();
            m.max_iterations = m.max_iterations.min(MAX_BUDGET);
            check_colouring(m)?;
            format!("{edit}, sanitize()")
        }
        17 => {
            // An anti-aliased subframe, or a whole anti-aliased frame.
            m.rendering = rng.pick(&[Rendering::Smooth, Rendering::Fast]);
            m.update_perturbation_state();
            let mut pixels = vec![0u8; m.width * m.height * 4];
            if rng.chance(0.5) {
                let jitter = (rng.wild(0.5), rng.wild(0.5));
                let jitter = if jitter.0.is_finite() && jitter.1.is_finite() {
                    jitter
                } else {
                    (0.25, -0.5)
                };
                m.render_jittered(&mut pixels, jitter);
                opaque(m, &pixels)?;
                format!("render_jittered {}x{} {} {jitter:?}", m.width, m.height, m.rendering)
            } else {
                let samples = rng.pick(&[0, 1, 2, 3, 5]);
                m.render_antialiased(&mut pixels, samples);
                opaque(m, &pixels)?;
                format!("render_antialiased {}x{} {} {samples}", m.width, m.height, m.rendering)
            }
        }
        18 => {
            // The GUI's reference work: done as a job on a copy of the view and
            // handed back, it is what the update on the view itself gives.
            let mut direct = m.clone();
            direct.update_perturbation_state();
            // One job: the reference it places is measured as the next
            // update measures it, so its table serves the view as it stands.
            let mut outstanding = m.update_perturbation_state_deferred();
            let mut jobs = 0;
            if outstanding {
                if let Some(update) = m.reference_job().run() {
                    m.adopt_reference(update);
                }
                jobs += 1;
                outstanding = m.update_perturbation_state_deferred();
            }
            // A frame with no rows or no columns has no viewport for any
            // reference to sit in, and searches again every time.
            if m.width * m.height > 0 {
                if outstanding {
                    return Err("a job's reference does not serve the view it was made for".into());
                }
                let bits = |v: &[[f32; 4]]| v.iter().flatten().map(|x| x.to_bits()).collect::<Vec<_>>();
                let same = match (m.active_orbit(), direct.active_orbit()) {
                    (Some(a), Some(b)) => {
                        bits(&a.values) == bits(&b.values)
                            && (a.escape_iteration(), a.bla.levels()) == (b.escape_iteration(), b.bla.levels())
                            && m.reference_offset() == direct.reference_offset()
                    }
                    (None, None) => true,
                    _ => false,
                };
                if !same {
                    return Err(format!(
                        "the job's reference (offset {:?}) is not the update's (offset {:?})",
                        m.reference_offset(),
                        direct.reference_offset()
                    ));
                }
            }
            check_basis(m)?;
            format!("deferred update, {jobs} jobs, adopt")
        }
        19 => {
            // The web app's render, given up part way or never: given up it
            // says so, and left alone it draws the plain render's frame. And
            // the GPU's colour pass, as the CPU does it: the frame's escapes
            // coloured are its Smooth render.
            m.rendering = rng.pick(&[Rendering::Smooth, Rendering::Fast]);
            m.update_perturbation_state();
            let mut plain = vec![0u8; m.width * m.height * 4];
            m.render(&mut plain);
            opaque(m, &plain)?;
            let after = rng.pick(&[None, Some(0), Some(1), Some(4)]);
            let cancel = Cancel::new();
            let mut pixels = vec![0u8; plain.len()];
            let drawn = std::thread::scope(|scope| {
                if let Some(ms) = after {
                    let cancel = &cancel;
                    scope.spawn(move || {
                        std::thread::sleep(Duration::from_millis(ms));
                        cancel.cancel();
                    });
                }
                m.render_cancellable(&mut pixels, PIXEL_CENTRE, Some(&cancel))
            });
            match drawn {
                Err(_) if after.is_none() => return Err("a render nothing cancelled was given up".into()),
                Ok(()) if pixels != plain => return Err("a cancellable render drew another frame".into()),
                _ => {}
            }
            if m.rendering == Rendering::Smooth {
                m.colour_escapes(&m.escape_frame(), &mut pixels);
                if pixels != plain {
                    return Err(format!(
                        "the escape frame coloured is not the render, {} mapping, {:?}, {:?}",
                        m.mapping, m.stripes, m.shading
                    ));
                }
            }
            format!(
                "render_cancellable {}x{} {} cancelled after {after:?} ms -> {}",
                m.width,
                m.height,
                m.rendering,
                drawn.is_ok()
            )
        }
        _ => {
            let one_period = rng.chance(0.5);
            let placed = m.place_reference_at_nucleus(one_period);
            // Left as it was where none is placed, and so not yet brought up
            // to date with the view.
            if placed {
                check_basis(m)?;
            }
            format!("place_reference_at_nucleus({one_period}) -> {placed}")
        }
    })
}

/// One case: a dump or the default view, then a run of steps. `Err` describes
/// the first broken promise, with the steps that led to it.
fn case(seed: u64) -> Result<(), String> {
    let rng = &mut Rng(seed);
    let log = std::env::var_os("FUZZ_LOG").is_some();
    let mut steps: Vec<String> = Vec::new();
    let mut m = if rng.chance(0.5) {
        let dump = random_dump(rng);
        if log {
            eprintln!("  load_state({dump})");
        }
        steps.push(format!("load_state({dump})"));
        match Mandelbrot::load_state(&dump) {
            Ok(m) => {
                LOADED.fetch_add(1, Ordering::Relaxed);
                check_loaded(&m).map_err(|e| format!("{e}\n  after {dump}"))?;
                m
            }
            Err(_) => {
                REJECTED.fetch_add(1, Ordering::Relaxed);
                Mandelbrot::default()
            }
        }
    } else {
        Mandelbrot::default()
    };
    affordable(&mut m);
    let mut other = Mandelbrot::default();
    other.set_resolution(rng.pick(&[1, 5, 64]), rng.pick(&[1, 7, 64]));
    for _ in 0..rng.below(40) + 1 {
        // A step that breaks a promise itself says so; one that leaves the
        // view broken is named as the last step.
        let outcome = step(rng, &mut m, &mut other).and_then(|s| {
            steps.push(s);
            check_view(&m)
        });
        if log && outcome.is_ok() {
            let (z, p) = (m.zoom.x, m.position);
            let reference = m.reference_offset();
            eprintln!(
                "  {}   [zoom {z:e}, centre ({}, {}), reference at {reference:?}]",
                steps.last().unwrap(),
                p.x,
                p.y
            );
        }
        if let Err(e) = outcome {
            return Err(format!("{e}\n  after: {}", steps.join("\n         ")));
        }
    }
    render(&m).map_err(|e| format!("{e}\n  after: {}", steps.join("\n         ")))
}

fn main() {
    let (mut seconds, mut numbers) = (30, Vec::new());
    let mut args = std::env::args().skip(1);
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--seconds" => seconds = args.next().expect("--seconds N").parse().unwrap(),
            _ => numbers.push(arg.parse::<u64>().expect("fuzz [cases] [seed] [--seconds N]")),
        }
    }
    let cases = numbers.first().copied().unwrap_or(500);
    let seed = numbers.get(1).copied().unwrap_or(1);

    // Panics are caught and reported per case; the default hook would print
    // each one's message a second time.
    panic::set_hook(Box::new(|_| {}));
    let (mut failures, mut slowest) = (0, (Duration::ZERO, seed));
    for i in 0..cases {
        let case_seed = seed + i;
        let (sender, receiver) = mpsc::channel();
        let started = Instant::now();
        std::thread::spawn(move || {
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| case(case_seed))).unwrap_or_else(|payload| {
                let message = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                // Replay the case to recover its steps: the panic lost them.
                Err(format!("panic: {message} (replay with FUZZ_LOG=1 fuzz 1 {case_seed})"))
            });
            let _ = sender.send(outcome);
        });
        match receiver.recv_timeout(Duration::from_secs(seconds)) {
            Ok(Ok(())) => {}
            Ok(Err(e)) => {
                failures += 1;
                println!("case {case_seed}: {e}");
            }
            Err(_) => {
                println!(
                    "case {case_seed}: still running after {seconds} s (replay with FUZZ_LOG=1 fuzz 1 {case_seed})"
                );
                std::process::exit(2);
            }
        }
        slowest = slowest.max((started.elapsed(), case_seed));
    }
    println!(
        "{cases} cases from seed {seed}: {failures} failed; {} dumps loaded, {} rejected; slowest {:.2} s (case {})",
        LOADED.load(Ordering::Relaxed),
        REJECTED.load(Ordering::Relaxed),
        slowest.0.as_secs_f64(),
        slowest.1
    );
    std::process::exit((failures > 0) as i32);
}
