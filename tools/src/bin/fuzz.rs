use std::panic::{self, AssertUnwindSafe};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::mpsc;
use std::time::{Duration, Instant};

use clap::Parser;
use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::histogram::HistogramMode;
use rsfractal_mandelbrot::mandelbrot::{
    BAILOUT_RANGE, Coloring, DENSITY_RANGE, MAX_DIMENSION, MAX_ITERATIONS, MAX_ZOOM, MIN_ZOOM, Mandelbrot, Mapping,
    PERIOD_RANGE, PIXEL_CENTRE, Rendering,
};
use rsfractal_mandelbrot::palette;
use rsfractal_mandelbrot::perturbation::{complex_from_f64, required_precision_bits, to_f64_parts};
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};
use rsfractal_tools::rng::Rng;

/// Makes random calls on hostile and ordinary states, as the GUI, the flight and
/// the web app would, and checks that nothing panics, hangs or draws garbage.
///
/// Case `i` uses seed `seed + i`: `fuzz --log 1 <seed>` replays one case and prints
/// its steps. Exits with 1 if a case failed, and with 2 as soon as one times out.
/// Use `--release`, and only trust a timeout that repeats under
/// `tools/perf_lock.py exclusive`.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[arg(default_value_t = 500)]
    cases: u64,
    #[arg(default_value_t = 1)]
    seed: u64,
    /// Time limit for a case.
    #[arg(long, value_name = "N", default_value_t = 30)]
    seconds: u64,
    /// Print each case's steps as they run.
    #[arg(long, env = "FUZZ_LOG", value_parser = clap::builder::FalseyValueParser::new())]
    log: bool,
}

const MAX_PIXELS: usize = 4096;
const MAX_BUDGET: usize = 20_000;

static LOADED: AtomicUsize = AtomicUsize::new(0);
static REJECTED: AtomicUsize = AtomicUsize::new(0);

fn wild(rng: &mut Rng, scale: f64) -> f64 {
    if rng.chance(0.6) {
        (rng.unit() * 2.0 - 1.0) * scale
    } else {
        rng.pick(&[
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

/// One of `values`, or rarely one the field may not accept.
fn json_value(rng: &mut Rng, values: &[&str]) -> String {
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
        // More bits than the deepest zoom needs, which loading must cut.
        6 => format!("\"0.1{}1+0.1i\"", "0".repeat(rng.pick(&[1000, 1100, 1300]))),
        _ => "\"-0.10111110011+0.00100001101111i\"".into(),
    }
}

enum Values {
    One(&'static [&'static str]),
    Pair(&'static [&'static str]),
    Object(&'static [(&'static str, &'static [&'static str])]),
    Centre,
    /// A field that only older versions wrote.
    Old(&'static [&'static str]),
}

impl Values {
    fn draw(&self, rng: &mut Rng) -> String {
        match self {
            Self::One(values) => json_value(rng, values),
            Self::Pair(values) if rng.chance(0.99) => {
                let (x, y) = (json_value(rng, values), json_value(rng, values));
                format!("{{\"x\": {x}, \"y\": {y}}}")
            }
            Self::Pair(_) => rng.pick(&["null", "[1, 2]", "{\"x\": 1}", "3"]).into(),
            Self::Object(fields) => {
                let mut parts = Vec::new();
                for (name, values) in *fields {
                    if rng.chance(0.8) {
                        parts.push(format!("\"{name}\": {}", json_value(rng, values)));
                    }
                }
                format!("{{{}}}", parts.join(", "))
            }
            Self::Centre => json_centre(rng),
            Self::Old(values) => rng.pick(values).into(),
        }
    }
}

const SIZES: &[&str] = &[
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
const BOOLS: &[&str] = &["true", "false"];
const REALS: &[&str] = &["0", "-0", "0.5", "1", "-1", "7", "24", "400", "1e30", "-3e38", "1e-45"];

/// Reordering these changes what every seed does.
const FIELDS: &[(&str, Values)] = &[
    ("width", Values::One(SIZES)),
    ("height", Values::One(SIZES)),
    (
        "position",
        Values::Pair(&[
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
        ]),
    ),
    (
        "zoom",
        Values::Pair(&[
            "2", "1e-5", "1e-12", "1e-50", "1e-299", "1e-300", "1e-310", "1e3", "1e4", "0", "-1", "1e300",
        ]),
    ),
    (
        "rotation",
        Values::One(&["0", "0.5", "3.14159", "-3.2", "100", "1e10", "1e300", "-1e308"]),
    ),
    ("rendering", Values::One(&["\"Smooth\"", "\"Fast\""])),
    ("coloring", Values::One(&["\"LCH\"", "\"Palette\""])),
    (
        "bailout",
        Values::One(&[
            "65536", "4", "2", "0", "-1", "1e6", "1e18", "1e30", "3e38", "-3e38", "1e-45",
        ]),
    ),
    (
        "max_iterations",
        Values::One(&[
            "0",
            "1",
            "2",
            "16",
            "300",
            "1000",
            "4194304",
            "8388608",
            "1000000000000",
        ]),
    ),
    (
        "exponent",
        Values::One(&["1", "0", "-0", "-1", "0.1", "5", "100", "1e-30", "3e38", "-3e38"]),
    ),
    (
        "selected_palette",
        Values::One(&["0", "1", "2", "3", "11", "12", "1000"]),
    ),
    (
        "mapping",
        Values::One(&["\"Budget\"", "\"Cyclic\"", "\"Linear\"", "\"Histogram\""]),
    ),
    ("histogram", Values::One(&["\"Live\"", "\"Smoothed\"", "\"Frozen\""])),
    (
        "stripes",
        Values::Object(&[
            ("enabled", BOOLS),
            ("density", &["0", "1", "5", "32", "33", "4294967295"]),
            ("blend", REALS),
            ("memory", REALS),
        ]),
    ),
    (
        "shading",
        Values::Object(&[
            ("distance", BOOLS),
            ("relief", BOOLS),
            ("light_angle", &["45", "-1e-30", "360", "-720.5", "3e38"]),
            ("light_height", REALS),
            ("relief_strength", REALS),
            ("specular", REALS),
        ]),
    ),
    (
        "density",
        Values::One(&["1", "0", "-0", "-2", "1e-30", "0.0009", "0.125", "64", "65", "3e38"]),
    ),
    (
        "phase",
        Values::One(&["0", "-0", "0.5", "0.99999994", "1", "-0.25", "-1e-30", "7.5", "3e38"]),
    ),
    (
        "period",
        Values::One(&["0", "1", "64", "4194304", "4194305", "4294967295"]),
    ),
    ("reverse", Values::One(BOOLS)),
    ("antialiasing", Values::One(BOOLS)),
    ("samples", Values::One(&["0", "1", "16", "256", "257", "1000000000000"])),
    ("high_precision_position", Values::Centre),
    (
        "reference_point",
        Values::Old(&["null", "[1, 2]", "\"x\"", "{\"re\": [1e300]}"]),
    ),
    ("reference_offset", Values::Old(&["[1e300, -1e300]", "null"])),
    ("perturbation_dirty", Values::Old(&["true", "1"])),
];

fn random_dump(rng: &mut Rng) -> String {
    let mut fields = Vec::new();
    for (name, values) in FIELDS {
        let value = values.draw(rng);
        if rng.chance(0.75) {
            fields.push(format!("\"{name}\": {value}"));
        }
    }
    format!("{{{}}}", fields.join(", "))
}

fn check_view(m: &Mandelbrot) -> Result<(), String> {
    let z = m.zoom;
    if !(MIN_ZOOM..=MAX_ZOOM).contains(&z.x) {
        return Err(format!("zoom {:e} out of range", z.x));
    }
    // `Mandelbrot::set_zoom` takes a height of 0 as 1.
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

/// Only holds once the reference is up to date: right after a zoom, the old one can be out of f32's range.
fn check_basis(m: &Mandelbrot) -> Result<(), String> {
    if m.active_orbit().is_some() {
        let b = m.perturbation_basis();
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

fn check_loaded(m: &Mandelbrot) -> Result<(), String> {
    check_view(m)?;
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
    if m.max_iterations > MAX_ITERATIONS {
        return Err(format!("max_iterations {}", m.max_iterations));
    }
    if !(m.rotation.is_finite() && m.rotation.abs() <= std::f64::consts::PI) {
        return Err(format!("rotation {}", m.rotation));
    }
    check_colouring(m)?;
    if let Some(hp) = &m.high_precision_position
        && hp.precision() > required_precision_bits(MIN_ZOOM)
    {
        return Err(format!("centre carries {} bits", hp.precision()));
    }
    Ok(())
}

fn check_colouring(m: &Mandelbrot) -> Result<(), String> {
    if !DENSITY_RANGE.contains(&m.density)
        || !(0.0..1.0).contains(&m.phase)
        || !PERIOD_RANGE.contains(&m.period)
        || !(1..=MAX_SAMPLES).contains(&m.samples)
        || m.selected_palette >= palette::all().len()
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
    opaque(m, &m.image(1))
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

/// `resized` is a size the view may take while a job is under way.
fn step(rng: &mut Rng, m: &mut Mandelbrot, resized: (usize, usize)) -> Result<String, String> {
    let small = |rng: &mut Rng| rng.pick(&[0usize, 1, 2, 3, 7, 33, 64, 640, 4096]);
    Ok(match rng.below(20) {
        0 | 1 | 3 => {
            let (fx, fy) = (wild(rng, 1.0) + 0.5, wild(rng, 1.0) + 0.5);
            let factor = if rng.chance(0.7) {
                rng.pick(&[0.5, 0.96, 1.04, 2.0, 1e-3, 1e3])
            } else {
                wild(rng, 10.0)
            };
            m.zoom_toward(fx, fy, factor);
            format!("zoom_toward({fx}, {fy}, {factor})")
        }
        2 => {
            let offset = (wild(rng, 1.0) * m.zoom.x, wild(rng, 1.0) * m.zoom.x);
            let factor = rng.pick(&[1e-30, 1e-300, 1e30, 1e300, 0.96, f64::NAN, 0.0, -0.5]);
            m.zoom_toward_offset(offset, factor);
            format!("zoom_toward_offset({offset:?}, {factor})")
        }
        4 | 5 => {
            let (dx, dy) = (wild(rng, 1e3), wild(rng, 1e3));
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
                wild(rng, 4.0)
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
            let suggested = m.suggested_max_iterations(None);
            if suggested > MAX_ITERATIONS.max(m.max_iterations) {
                return Err(format!("suggested a budget of {suggested}"));
            }
            m.max_iterations = suggested.min(MAX_BUDGET);
            format!("max_iterations = suggested_max_iterations() = {suggested}")
        }
        12 => {
            let grid = rng.pick(&[0, 1, 2, 5, 24]);
            let aim = (wild(rng, 0.4), wild(rng, 0.4));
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
            // The web app's render: a job on a copy of the view, which may have moved when it is adopted.
            let mut job = m.clone();
            job.update_perturbation_state();
            let meanwhile = match rng.below(3) {
                0 => String::new(),
                1 => {
                    m.set_resolution(resized.0, resized.1);
                    format!(", set_resolution({}, {})", resized.0, resized.1)
                }
                _ => {
                    let (dx, dy) = (wild(rng, 64.0), wild(rng, 64.0));
                    m.pan(dx, dy);
                    format!(", pan({dx}, {dy})")
                }
            };
            if let Some(update) = job.reference_update() {
                m.adopt_reference(update);
            }
            let mut next = m.clone();
            next.update_perturbation_state();
            check_basis(&next)?;
            format!("job: reference_update(){meanwhile}, adopt_reference()")
        }
        14 => {
            match rng.below(3) {
                0 => m.bailout = wild(rng, 1e6) as f32,
                1 => m.exponent = wild(rng, 10.0) as f32,
                _ => m.max_iterations = rng.pick(&[0, 1, 5, 300, usize::MAX]),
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
                    (stripes.blend, stripes.memory) = (wild(rng, 2.0) as f32, wild(rng, 1e3) as f32);
                    format!("stripes = {:?}", m.stripes)
                }
                10 => {
                    let shading = &mut m.shading;
                    (shading.distance, shading.relief) = (rng.chance(0.5), rng.chance(0.5));
                    shading.light_angle = wild(rng, 1e3) as f32;
                    shading.light_height = wild(rng, 10.0) as f32;
                    (shading.relief_strength, shading.specular) = (wild(rng, 2.0) as f32, wild(rng, 3.0) as f32);
                    format!("shading = {:?}", m.shading)
                }
                1 => {
                    m.density = wild(rng, 64.0) as f32;
                    format!("density = {}", m.density)
                }
                2 => {
                    m.phase = wild(rng, 2.0) as f32;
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
                    m.selected_palette = rng.below(palette::all().len() + 2);
                    format!("selected_palette = {}", m.selected_palette)
                }
                6 => {
                    m.coloring = rng.pick(&[Coloring::Palette, Coloring::LCH]);
                    format!("coloring = {}", m.coloring)
                }
                _ => {
                    // `advance_phase` expects a phase in range.
                    m.sanitize();
                    let cycles = wild(rng, 3.0) as f32;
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
            m.rendering = rng.pick(&[Rendering::Smooth, Rendering::Fast]);
            m.update_perturbation_state();
            let mut pixels = vec![0u8; m.width * m.height * 4];
            if rng.chance(0.5) {
                let jitter = (wild(rng, 0.5), wild(rng, 0.5));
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
            let mut direct = m.clone();
            direct.update_perturbation_state();
            let job = m.update_perturbation_state_deferred();
            let mut outstanding = false;
            if job {
                if let Some(update) = m.reference_job().run(None) {
                    m.adopt_reference(update);
                }
                outstanding = m.update_perturbation_state_deferred();
            }
            // A frame with no pixels never keeps a reference.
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
            format!("deferred update, {} jobs, adopt", job as usize)
        }
        _ => {
            // A cancellable render that finishes and the coloured escape frame must both match the plain render.
            m.rendering = rng.pick(&[Rendering::Smooth, Rendering::Fast]);
            m.update_perturbation_state();
            let plain = m.image(1);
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
    })
}

fn case(seed: u64, log: bool) -> Result<(), String> {
    let rng = &mut Rng(seed);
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
    let resized = (rng.pick(&[1, 5, 64]), rng.pick(&[1, 7, 64]));
    for _ in 0..rng.below(40) + 1 {
        let outcome = step(rng, &mut m, resized).and_then(|s| {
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
    let Args {
        cases,
        seed,
        seconds,
        log,
    } = Args::parse();

    // Panics are caught and reported below.
    panic::set_hook(Box::new(|_| {}));
    let (mut failures, mut slowest) = (0, (Duration::ZERO, seed));
    for i in 0..cases {
        let case_seed = seed + i;
        let (sender, receiver) = mpsc::channel();
        let started = Instant::now();
        std::thread::spawn(move || {
            let outcome = panic::catch_unwind(AssertUnwindSafe(|| case(case_seed, log))).unwrap_or_else(|payload| {
                let message = payload
                    .downcast_ref::<String>()
                    .cloned()
                    .or_else(|| payload.downcast_ref::<&str>().map(|s| s.to_string()))
                    .unwrap_or_default();
                Err(format!("panic: {message} (replay with fuzz --log 1 {case_seed})"))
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
                println!("case {case_seed}: still running after {seconds} s (replay with fuzz --log 1 {case_seed})");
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
