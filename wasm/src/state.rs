//! A view to keep or pass on: as a link, the page's own address with the view
//! in its fragment, or as the `state.json` the native viewer's debug dump
//! writes, which `rsfractal-gui state.json` renders. Either way what comes in
//! is brought into range by the library's `sanitize`, as a dump is on load.
//! Plain Rust, so it is tested natively.
//!
//! A link names the view and how it is drawn, not the canvas: the page that
//! opens it draws it at its own size, keeping the half-width. A deep centre is
//! written exactly, in hexadecimal floating point, a quarter of the length of
//! the binary a dump holds it in: a view at 1e-100 makes a link of about 290
//! characters. A decimal centre, as other explorers write them, is read to an
//! f64's seventeen digits, which place a view down to about 1e-13. Reading
//! every digit of a longer one takes dashu's decimal-to-binary conversion,
//! which would add a tenth to the page's download.

use std::ops::RangeInclusive;
use std::str::FromStr;

use dashu::complex::CBig;
use dashu::float::FBig;
use rsfractal_mandelbrot::antialias::{DEFAULT_SAMPLES, MAX_SAMPLES};
use rsfractal_mandelbrot::mandelbrot::{
    BAILOUT_RANGE, Coloring, DENSITY_RANGE, EXPONENT_RANGE, MAX_ITERATIONS, Mandelbrot, Mapping, PERIOD_RANGE,
    Rendering, turned,
};
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE, Shading};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};
use rsfractal_mandelbrot::vector::Vector;

/// The link to a view: the fragment, without its `#`.
pub fn to_link(m: &Mandelbrot) -> String {
    let (re, im) = match &m.high_precision_position {
        Some(exact) => (format!("{:x}", exact.re()), format!("{:x}", exact.im())),
        None => (m.position.x.to_string(), m.position.y.to_string()),
    };
    let mut fields = vec![("re", re), ("im", im), ("zoom", format!("{:e}", m.zoom.x))];
    if m.rotation != 0.0 {
        fields.push(("rot", m.rotation.to_string()));
    }
    fields.extend([
        ("iter", m.max_iterations.to_string()),
        ("render", m.rendering.to_string()),
        ("color", m.coloring.to_string()),
    ]);
    if m.coloring == Coloring::Palette {
        fields.push(("palette", m.selected_palette.to_string()));
    }
    if m.reverse {
        fields.push(("rev", "1".to_string()));
    }
    // Only the mapping's own parameters: the exponent shapes the budget
    // ramp, the density or the period and the phase the cyclic ones. The
    // budget's is the one a link names no mapping for, as before there were
    // others.
    match m.mapping {
        Mapping::Budget => fields.push(("exp", m.exponent.to_string())),
        Mapping::Cyclic | Mapping::Histogram => fields.extend([
            ("map", m.mapping.to_string()),
            ("density", m.density.to_string()),
            ("phase", m.phase.to_string()),
        ]),
        Mapping::Linear => fields.extend([
            ("map", m.mapping.to_string()),
            ("period", m.period.to_string()),
            ("phase", m.phase.to_string()),
        ]),
    }
    // The shading, where it is on, and the relief's light where it is not a
    // new view's.
    if m.shading.distance {
        fields.push(("distance", "1".to_string()));
    }
    if m.shading.relief {
        fields.push(("relief", "1".to_string()));
        let (shading, default) = (&m.shading, Shading::default());
        for (key, value, default) in [
            ("light", shading.light_angle, default.light_angle),
            ("height", shading.light_height, default.light_height),
            ("strength", shading.relief_strength, default.relief_strength),
            ("highlight", shading.specular, default.specular),
        ] {
            if value != default {
                fields.push((key, value.to_string()));
            }
        }
    }
    // The stripes, while on: their density switches them on.
    if m.stripes.enabled {
        fields.extend([
            ("stripes", m.stripes.density.to_string()),
            ("blend", m.stripes.blend.to_string()),
            ("memory", m.stripes.memory.to_string()),
        ]);
    }
    fields.push(("bailout", m.bailout.to_string()));
    // Anti-aliasing only where it is not a new view's: on, at its samples.
    // The count is kept while it is off, for when it is turned on again.
    if !m.antialiasing {
        fields.push(("aa", "0".to_string()));
    }
    if m.samples != DEFAULT_SAMPLES {
        fields.push(("samples", m.samples.to_string()));
    }
    fields
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join("&")
}

/// The view a link names, if the fragment holds one: `None` for an empty
/// fragment, or one that names nothing this page reads. Fields a link leaves
/// out take their defaults.
pub fn from_link(fragment: &str) -> Result<Option<Mandelbrot>, String> {
    let fragment = fragment.strip_prefix('#').unwrap_or(fragment);
    let mut m = Mandelbrot::default();
    let (mut mapped, mut exponent) = (false, false);
    let mut centre = (None, None);
    let mut named = false;
    for field in fragment.split('&').filter(|f| !f.is_empty()) {
        let (key, value) = field.split_once('=').unwrap_or((field, ""));
        let bad = || format!("The link's {key} is not one this page can draw: \"{}\".", clip(value));
        match key {
            "re" => centre.0 = Some(Coordinate::parse(value).ok_or_else(bad)?),
            "im" => centre.1 = Some(Coordinate::parse(value).ok_or_else(bad)?),
            "zoom" => m.zoom.x = number(value).filter(|z| *z > 0.0).ok_or_else(bad)?,
            "rot" => m.rotation = number(value).ok_or_else(bad)?,
            "iter" => {
                m.max_iterations = whole(value, 1..=MAX_ITERATIONS as u32)
                    .map(|n| n as usize)
                    .ok_or_else(bad)?
            }
            "render" => m.rendering = Rendering::from_str(value).map_err(|_| bad())?,
            "color" => m.coloring = Coloring::from_str(value).map_err(|_| bad())?,
            "palette" => m.selected_palette = value.parse().map_err(|_| bad())?,
            "exp" => {
                m.exponent = within(value, EXPONENT_RANGE).ok_or_else(bad)?;
                exponent = true;
            }
            "map" => {
                m.mapping = Mapping::from_str(value).map_err(|_| bad())?;
                mapped = true;
            }
            "density" => m.density = within(value, DENSITY_RANGE).ok_or_else(bad)?,
            "phase" => m.phase = wrapped(value, 1.0).ok_or_else(bad)?,
            "period" => m.period = whole(value, PERIOD_RANGE).ok_or_else(bad)?,
            "rev" => m.reverse = flag(value).ok_or_else(bad)?,
            "stripes" => {
                m.stripes.density = whole(value, STRIPE_DENSITY_RANGE).ok_or_else(bad)?;
                m.stripes.enabled = true;
            }
            "distance" => m.shading.distance = flag(value).ok_or_else(bad)?,
            "relief" => m.shading.relief = flag(value).ok_or_else(bad)?,
            "light" => m.shading.light_angle = wrapped(value, 360.0).ok_or_else(bad)?,
            "height" => m.shading.light_height = within(value, LIGHT_HEIGHT_RANGE).ok_or_else(bad)?,
            "strength" => m.shading.relief_strength = within(value, 0.0..=1.0).ok_or_else(bad)?,
            "highlight" => m.shading.specular = within(value, SPECULAR_RANGE).ok_or_else(bad)?,
            "blend" => m.stripes.blend = within(value, 0.0..=1.0).ok_or_else(bad)?,
            "memory" => m.stripes.memory = within(value, STRIPE_MEMORY_RANGE).ok_or_else(bad)?,
            "bailout" => m.bailout = within(value, BAILOUT_RANGE).ok_or_else(bad)?,
            "aa" => m.antialiasing = flag(value).ok_or_else(bad)?,
            "samples" => {
                m.samples = whole(value, 1..=MAX_SAMPLES as u32)
                    .map(|n| n as usize)
                    .ok_or_else(bad)?
            }
            // Someone else's fragment, or a field from a later version.
            _ => continue,
        }
        named = true;
    }
    if !named {
        return Ok(None);
    }
    // An exponent and no mapping is the budget's, whatever a new view's
    // default: `to_link` names every other mapping, and so did every link
    // before there were others.
    if exponent && !mapped {
        m.mapping = Mapping::Budget;
    }
    match centre {
        (Some(Coordinate::Plain(x)), Some(Coordinate::Plain(y))) => m.position = Vector::new(x, y),
        (Some(re), Some(im)) => m.high_precision_position = Some(CBig::from_parts(re.exact(), im.exact())),
        (None, None) => {}
        _ => return Err("The link names only half of its centre.".into()),
    }
    m.sanitize();
    Ok(Some(m))
}

/// A part of the centre as a link holds it: exact, or as the f32 a shallow
/// view keeps.
enum Coordinate {
    Exact(FBig),
    Plain(f32),
}

/// The most significant digits a shortest f32 takes to write.
const F32_DIGITS: usize = 9;

impl Coordinate {
    /// Hexadecimal is exact. A decimal short enough to be an f32, as
    /// [`to_link`] writes a shallow centre, is read back as that f32; a
    /// longer one as an f64, exactly.
    fn parse(text: &str) -> Option<Self> {
        let unsigned = text.strip_prefix(['-', '+']).unwrap_or(text);
        if unsigned.starts_with("0x") || unsigned.starts_with("0X") {
            return FBig::from_str(text).ok().map(Self::Exact);
        }
        let digits = unsigned
            .split(['e', 'E'])
            .next()
            .unwrap_or_default()
            .trim_start_matches(['0', '.'])
            .bytes()
            .filter(u8::is_ascii_digit)
            .count();
        if digits <= F32_DIGITS
            && let Some(v) = text.parse::<f32>().ok().filter(|v| v.is_finite())
        {
            return Some(Self::Plain(v));
        }
        number(text).and_then(|v| FBig::try_from(v).ok()).map(Self::Exact)
    }

    fn exact(self) -> FBig {
        match self {
            Self::Exact(v) => v,
            // Finite, so exact.
            Self::Plain(v) => FBig::try_from(v).unwrap_or(FBig::ZERO),
        }
    }
}

/// The start of `text`, for a message: a link's centre can run to hundreds
/// of digits.
fn clip(text: &str) -> String {
    const SHOWN: usize = 40;
    match text.char_indices().nth(SHOWN) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

/// A switch, as a link writes it: `1` for on, `0` for off.
fn flag(text: &str) -> Option<bool> {
    match text {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Any number but NaN, clamped into `range`.
fn within(text: &str, range: RangeInclusive<f32>) -> Option<f32> {
    let value = text.trim().parse::<f32>().ok().filter(|v| !v.is_nan())?;
    Some(value.clamp(*range.start(), *range.end()))
}

/// Any number but NaN, rounded to a whole one and clamped into `range`.
fn whole(text: &str, range: RangeInclusive<u32>) -> Option<u32> {
    let value = text.trim().parse::<f64>().ok().filter(|v| !v.is_nan())?;
    Some(value.round().clamp(*range.start() as f64, *range.end() as f64) as u32)
}

/// Any finite number, wrapped into the first `period`, as a loaded view's is.
fn wrapped(text: &str, period: f32) -> Option<f32> {
    let value = text.trim().parse::<f32>().ok().filter(|v| v.is_finite())?;
    Some(turned(value, period))
}

/// A finite number: `inf` and `NaN` parse, and mean nothing here.
fn number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// The page's address, kept a link to the view on the screen.
///
/// The last link written is kept, so that the page passes over its own changes
/// to the address when it looks there for the visitor's.
pub struct Address {
    last: String,
}

impl Address {
    /// For a page that opens on the default view, which the address shows
    /// without a link until the view changes.
    pub fn new() -> Self {
        Self {
            last: to_link(&Mandelbrot::default()),
        }
    }

    /// The view is `link`'s: the fragment to put in the address, unless it
    /// already holds it.
    pub fn write(&mut self, link: String) -> Option<String> {
        (self.last != link).then(|| {
            let fragment = format!("#{link}");
            self.last = link;
            fragment
        })
    }

    /// The address now holds `fragment`, unescaped: the view it links to, if
    /// it names one and the page did not write it itself.
    pub fn follow(&mut self, fragment: &str) -> Result<Option<Mandelbrot>, String> {
        let fragment = fragment.strip_prefix('#').unwrap_or(fragment);
        if self.last == fragment {
            return Ok(None);
        }
        let view = from_link(fragment)?;
        if view.is_some() {
            self.last = fragment.to_string();
        }
        Ok(view)
    }
}

/// The view as the native viewer's debug dump writes it.
pub fn to_json(m: &Mandelbrot) -> String {
    // The state is plain data and every float in it is finite, so this cannot
    // fail; an empty file would say so if it ever did.
    serde_json::to_string_pretty(m).unwrap_or_default()
}

/// A dump's view: the native viewer's `state.json`, or one saved here.
pub fn from_json(text: &str) -> Result<Mandelbrot, String> {
    Mandelbrot::load_state(text).map_err(|e| format!("The file is not a view this page can read: {e}."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsfractal_mandelbrot::mandelbrot::EXPONENT_RANGE;
    use rsfractal_mandelbrot::perturbation::complex_from_f64;

    /// The fields a link carries, compared exactly.
    fn same_view(a: &Mandelbrot, b: &Mandelbrot) {
        assert_eq!(a.high_precision_position, b.high_precision_position);
        assert_eq!((a.position.x, a.position.y), (b.position.x, b.position.y));
        assert_eq!((a.zoom.x, a.rotation), (b.zoom.x, b.rotation));
        assert_eq!(
            (a.max_iterations, a.rendering, a.coloring),
            (b.max_iterations, b.rendering, b.coloring)
        );
        assert_eq!(
            (a.selected_palette, a.exponent, a.bailout),
            (b.selected_palette, b.exponent, b.bailout)
        );
        assert_eq!((a.mapping, a.density, a.phase), (b.mapping, b.density, b.phase));
        assert_eq!((a.period, a.reverse), (b.period, b.reverse));
        assert_eq!((a.antialiasing, a.samples), (b.antialiasing, b.samples));
        assert_eq!(a.stripes, b.stripes);
        assert_eq!(a.shading, b.shading);
    }

    /// The shading says which of its two is on, and the relief's light only
    /// where it is not a new view's; off, the light stays behind.
    #[test]
    fn the_shading_round_trips_through_its_link() {
        let mut m = Mandelbrot::default();
        m.shading.distance = true;
        let link = to_link(&m);
        assert!(link.contains("&distance=1&bailout"), "{link}");
        assert!(!link.contains("relief") && !link.contains("light"), "{link}");
        same_view(&reloaded(&m), &m);

        m.shading.relief = true;
        assert!(to_link(&m).contains("&distance=1&relief=1&bailout"), "{}", to_link(&m));
        same_view(&reloaded(&m), &m);
        (m.shading.light_angle, m.shading.light_height) = (300.5, 0.25);
        (m.shading.relief_strength, m.shading.specular) = (0.5, 0.0);
        let link = to_link(&m);
        assert!(
            link.contains("&relief=1&light=300.5&height=0.25&strength=0.5&highlight=0&bailout"),
            "{link}"
        );
        same_view(&reloaded(&m), &m);
        // One setting off a new view's is the only one written.
        m.shading = Shading {
            relief: true,
            specular: 1.25,
            ..Shading::default()
        };
        assert!(
            to_link(&m).contains("&relief=1&highlight=1.25&bailout"),
            "{}",
            to_link(&m)
        );
        same_view(&reloaded(&m), &m);

        // Off, the light stays behind and the link says nothing of it.
        m.shading.relief = false;
        same_view(&reloaded(&m), &Mandelbrot::default());

        // Into range, and only a switch switches.
        let m = from_link("re=0&im=0&zoom=1&relief=1&light=-45&height=99&strength=-1&highlight=inf")
            .unwrap()
            .unwrap();
        let shading = m.shading;
        assert_eq!(
            (
                shading.light_angle,
                shading.light_height,
                shading.relief_strength,
                shading.specular
            ),
            (315.0, 8.0, 0.0, 2.0)
        );
        for bad in [
            "distance=yes",
            "relief=",
            "light=nan",
            "height=x",
            "strength=",
            "highlight=-",
        ] {
            let field = bad.split('=').next().unwrap();
            let error = from_link(&format!("re=0&im=0&{bad}")).unwrap_err();
            assert!(error.contains(&format!("link's {field} ")), "{bad}: {error}");
        }
    }

    /// Stripes carry their settings while on, and nothing while off.
    #[test]
    fn stripes_round_trip_through_their_link() {
        let mut m = Mandelbrot::default();
        assert!(!to_link(&m).contains("stripes"));
        m.stripes.enabled = true;
        m.stripes.density = 9;
        m.stripes.blend = 0.5;
        m.stripes.memory = 64.0;
        let link = to_link(&m);
        assert!(link.contains("&stripes=9&blend=0.5&memory=64&bailout"), "{link}");
        same_view(&reloaded(&m), &m);
        // Off, the settings stay behind and the link says nothing of them.
        m.stripes.enabled = false;
        same_view(&reloaded(&m), &Mandelbrot::default());
        assert!(from_link("#re=0&im=0&zoom=1&stripes=many").is_err());
    }

    fn reloaded(m: &Mandelbrot) -> Mandelbrot {
        from_link(&format!("#{}", to_link(m))).unwrap().unwrap()
    }

    #[test]
    fn a_shallow_view_round_trips_through_its_link() {
        let mut m = Mandelbrot::default();
        (m.position.x, m.position.y) = (-0.743_643_9, 0.131_825_9);
        m.zoom.x = 3.2e-4;
        m.rotation = -1.047_197_551_196_597_6;
        m.max_iterations = 4321;
        m.rendering = Rendering::Smooth;
        m.coloring = Coloring::Palette;
        m.selected_palette = 2;
        m.mapping = Mapping::Budget;
        m.exponent = 0.7;
        m.bailout = 1e6;
        let link = to_link(&m);
        assert_eq!(
            link,
            "re=-0.7436439&im=0.1318259&zoom=3.2e-4&rot=-1.0471975511965976&iter=4321&render=Smooth\
             &color=Palette&palette=2&exp=0.7&bailout=1000000"
        );
        same_view(&reloaded(&m), &m);
        // Characters a URL fragment carries as they are.
        assert!(
            link.bytes().all(|b| b.is_ascii_alphanumeric() || b"=&.-+".contains(&b)),
            "{link}"
        );
    }

    /// A cyclic colouring carries its density and phase, and no exponent,
    /// which it does not read.
    #[test]
    fn a_cyclic_colouring_round_trips_through_its_link() {
        let mut m = Mandelbrot::default();
        m.mapping = Mapping::Cyclic;
        m.density = 0.125;
        m.phase = 0.375;
        let link = to_link(&m);
        assert!(link.contains("&map=Cyclic&density=0.125&phase=0.375&"), "{link}");
        assert!(!link.contains("exp="), "{link}");
        same_view(&reloaded(&m), &m);
        // A link from before the cyclic mapping keeps the budget's.
        let old = from_link("#re=-0.5&im=0&zoom=2e0&exp=0.7").unwrap().unwrap();
        assert_eq!((old.mapping, old.exponent), (Mapping::Budget, 0.7));
        assert!(from_link("#re=0&im=0&zoom=1&map=Spiral").is_err());
    }

    /// A linear colouring carries its period and phase, and a reversed one
    /// says so; a forward one does not, as no link before it did.
    #[test]
    fn a_linear_reversed_colouring_round_trips_through_its_link() {
        let mut m = Mandelbrot::default();
        (m.mapping, m.period, m.phase, m.reverse) = (Mapping::Linear, 300, 0.25, true);
        let link = to_link(&m);
        assert!(link.contains("&rev=1&map=Linear&period=300&phase=0.25&"), "{link}");
        assert!(!link.contains("exp=") && !link.contains("density="), "{link}");
        same_view(&reloaded(&m), &m);
        m.reverse = false;
        assert!(!to_link(&m).contains("rev="));
        same_view(&reloaded(&m), &m);
        let clamped = from_link("#re=0&im=0&zoom=1&map=Linear&period=0").unwrap().unwrap();
        assert_eq!(clamped.period, 1);
        assert!(from_link("#re=0&im=0&zoom=1&period=x").is_err());
    }

    /// The centre of a deep view is exact, to every bit, and the link stays
    /// short: a quarter of the dump's binary digits.
    #[test]
    fn a_deep_centre_round_trips_exactly() {
        let mut m = Mandelbrot::default();
        m.zoom.x = 1e-100;
        m.sanitize();
        let pixel = complex_from_f64(1e-102, -3e-103, 400);
        m.high_precision_position = Some(complex_from_f64(-0.75, 0.1, 400) + pixel);
        m.sanitize();
        let link = to_link(&m);
        assert!(link.starts_with("re=-0x"), "{link}");
        assert!(link.len() < 340, "{} characters: {link}", link.len());
        let back = reloaded(&m);
        same_view(&back, &m);
        let dump = serde_json::to_string(&m).unwrap();
        assert!(link.len() * 3 < dump.len(), "{link} against {dump}");

        // On an axis, and at the origin: zeros written and read as such.
        for (re, im) in [(0.0, 1.0), (-1.5, 0.0), (0.0, 0.0)] {
            m.high_precision_position = Some(complex_from_f64(re, im, 400));
            m.sanitize();
            same_view(&reloaded(&m), &m);
        }
    }

    /// Centres as other explorers share them: long decimals, read as the
    /// nearest f64, and from then on written exactly.
    #[test]
    fn a_long_decimal_centre_is_read_as_an_f64() {
        let re = "-0.743643887037158704752191506114774";
        let im = "0.131825904205311970493132056385139";
        let m = from_link(&format!("re={re}&im={im}&zoom=1e-12")).unwrap().unwrap();
        let exact = m.high_precision_position.clone().unwrap();
        assert_eq!(exact.re().to_f64().value(), re.parse::<f64>().unwrap());
        assert_eq!(exact.im().to_f64().value(), im.parse::<f64>().unwrap());
        same_view(&reloaded(&m), &m);
        assert!(from_link("re=1.00000000000000000000000001e400&im=0").is_err());
        // Nine digits or fewer is an f32's, as a shallow link writes it.
        let shallow = from_link("re=-0.7436439&im=+0.1318259&zoom=1e-3").unwrap().unwrap();
        assert!(shallow.high_precision_position.is_none());
        assert_eq!((shallow.position.x, shallow.position.y), (-0.743_643_9, 0.131_825_9));
    }

    /// Anti-aliasing turned off, or at another count, says so; a link that
    /// says neither is anti-aliased as a new view is.
    #[test]
    fn the_antialiasing_round_trips_through_its_link() {
        let mut m = Mandelbrot::default();
        (m.antialiasing, m.samples) = (false, 64);
        let link = to_link(&m);
        assert!(link.ends_with("&aa=0&samples=64"), "{link}");
        same_view(&reloaded(&m), &m);
        m.antialiasing = true;
        assert!(to_link(&m).ends_with("&bailout=65536&samples=64"), "{}", to_link(&m));
        same_view(&reloaded(&m), &m);
        let on = from_link("re=0&im=0&zoom=1&aa=1&samples=999").unwrap().unwrap();
        assert_eq!(
            (on.antialiasing, on.samples),
            (true, rsfractal_mandelbrot::antialias::MAX_SAMPLES)
        );
        for bad in ["aa=yes", "aa=", "samples=x"] {
            let field = bad.split('=').next().unwrap();
            let error = from_link(&format!("re=0&im=0&{bad}")).unwrap_err();
            assert!(error.contains(&format!("link's {field} ")), "{bad}: {error}");
        }
    }

    #[test]
    fn a_link_leaves_out_what_it_does_not_need() {
        let m = Mandelbrot::default();
        let link = to_link(&m);
        assert!(
            !link.contains("rot=") && !link.contains("exp=") && !link.contains("rev="),
            "{link}"
        );
        assert!(!link.contains("aa=") && !link.contains("samples="), "{link}");
        let mut lch = Mandelbrot::default();
        lch.coloring = Coloring::LCH;
        assert!(!to_link(&lch).contains("palette="));
        // And what is left out comes back as the default.
        let minimal = from_link("re=-0.5&im=0&zoom=2").unwrap().unwrap();
        same_view(&minimal, &m);
    }

    #[test]
    fn fragments_that_are_not_views_are_passed_over() {
        assert!(from_link("").unwrap().is_none());
        assert!(from_link("#").unwrap().is_none());
        assert!(from_link("#section-2").unwrap().is_none());
        assert!(from_link("#utm=x&&").unwrap().is_none());
        // A field from a later version is skipped, and the rest still read.
        let m = from_link("zoom=0.5&future=1").unwrap().unwrap();
        assert_eq!(m.zoom.x, 0.5);
    }

    #[test]
    fn a_bad_field_says_which_and_loads_nothing() {
        for (link, field) in [
            ("re=abc&im=0", "re"),
            ("re=-0x1.zzp-1&im=0", "re"),
            ("re=0&im=inf", "im"),
            ("zoom=0", "zoom"),
            // Below the smallest f64, it reads as no zoom at all.
            ("zoom=1e-999", "zoom"),
            ("zoom=-1", "zoom"),
            ("zoom", "zoom"),
            ("rot=NaN", "rot"),
            ("iter=many", "iter"),
            ("render=Pretty", "render"),
            ("color=Blue", "color"),
            ("palette=-1", "palette"),
            ("exp=", "exp"),
            ("rev=yes", "rev"),
            ("bailout=nan", "bailout"),
        ] {
            let error = from_link(link).unwrap_err();
            assert!(error.contains(&format!("link's {field} ")), "{link}: {error}");
        }
        assert!(from_link("re=0.25").unwrap_err().contains("half"));
        // A long bad value is cut short in the message.
        let error = from_link(&format!("re=0x1.{}q&im=0", "f".repeat(500))).unwrap_err();
        assert!(error.len() < 120 && error.ends_with("…\"."), "{error}");
        assert!(from_link("im=0x1p-3").unwrap_err().contains("half"));
    }

    /// What a link asks for is held to what the panel and the renderers take.
    #[test]
    fn a_link_is_brought_into_range() {
        let m = from_link("re=1e30&im=-1e30&zoom=1e-320&rot=7&iter=0&exp=99&bailout=1&palette=99&color=Palette")
            .unwrap()
            .unwrap();
        assert!(
            m.position.x.abs() <= 1e3 && m.position.y.abs() <= 1e3,
            "{:?}",
            m.position
        );
        assert_eq!(m.zoom.x, 1e-300);
        assert!(m.rotation.abs() <= std::f64::consts::PI);
        assert_eq!(
            (m.max_iterations, m.exponent, m.bailout),
            (1, *EXPONENT_RANGE.end(), 4.0)
        );
        assert_eq!(m.selected_palette, 0);

        // A centre too precise for any zoom is cut to what the deepest needs,
        // and one half hexadecimal, half plain, is read exactly.
        let long = format!("re=0x1.{}p-1&im=0.25&zoom=1e-20", "5".repeat(2000));
        let m = from_link(&long).unwrap().unwrap();
        let exact = m.high_precision_position.unwrap();
        assert!(exact.precision() < 2000 * 4, "{}", exact.precision());
        assert_eq!(exact.im().to_f64().value(), 0.25);
    }

    /// A number is held to its range, rounded where it is to be whole, and turned
    /// into its first period where it has one; what is no number is refused.
    #[test]
    fn numbers_are_brought_into_range() {
        assert_eq!(within(" 0.25 ", 0.0..=1.0), Some(0.25));
        assert_eq!(within("-inf", 4.0..=1e18), Some(4.0));
        assert_eq!(within("1e300", 4.0..=1e18), Some(1e18));
        assert_eq!(whole(" 2.6 ", 1..=32), Some(3));
        assert_eq!(whole("-5", 1..=32), Some(1));
        assert_eq!(whole("inf", 1..=32), Some(32));
        assert_eq!(wrapped(" 30 ", 360.0), Some(30.0));
        assert_eq!(wrapped("-90", 360.0), Some(270.0));
        assert_eq!(wrapped("360", 360.0), Some(0.0));
        assert_eq!(wrapped("-1e-7", 360.0), Some(0.0));
        assert_eq!(wrapped("inf", 360.0), None);
        for nonsense in ["nan", "", "east", "1x"] {
            assert_eq!(within(nonsense, 0.0..=1.0), None, "{nonsense}");
            assert_eq!(whole(nonsense, 1..=32), None, "{nonsense}");
            assert_eq!(wrapped(nonsense, 1.0), None, "{nonsense}");
        }
        // One step past the largest bailout, |z|² is still finite.
        let z2 = (*BAILOUT_RANGE.end() + 2.0) * (*BAILOUT_RANGE.end() + 2.0);
        assert!(z2.is_finite());
    }

    #[test]
    fn the_address_is_written_only_as_the_view_changes() {
        let home = to_link(&Mandelbrot::default());
        let mut address = Address::new();
        // The view is the one a page without a link opens on.
        assert_eq!(address.write(home), None);
        let mut m = Mandelbrot::default();
        m.zoom.x = 0.5;
        let link = to_link(&m);
        assert_eq!(address.write(link.clone()), Some(format!("#{link}")));
        assert_eq!(address.write(link.clone()), None);
        // The page finds its own write there: it is not followed.
        assert_eq!(address.follow(&format!("#{link}")).map(|m| m.is_some()), Ok(false));
    }

    #[test]
    fn the_address_follows_links_to_other_views() {
        let mut address = Address::new();
        let followed = address.follow("#re=-1&im=0&zoom=0.25").unwrap().unwrap();
        assert_eq!((followed.position.x, followed.zoom.x), (-1.0, 0.25));
        // Followed once: told of it again, as by a second hashchange, it is
        // the view on the screen already.
        assert!(address.follow("re=-1&im=0&zoom=0.25").unwrap().is_none());
        // Nor is it written back, unless the view moves on.
        assert_eq!(address.write("re=-1&im=0&zoom=0.25".into()), None);
        // A fragment that names no view, or a bad one, changes nothing: the
        // view on the screen is still the one last followed.
        assert!(address.follow("#section-2").unwrap().is_none());
        assert!(address.follow("#re=x&im=0").unwrap_err().contains("link's re"));
        assert!(address.follow("#re=-1&im=0&zoom=0.25").unwrap().is_none());
        assert!(address.follow("#zoom=0.5").unwrap().is_some());
    }

    #[test]
    fn a_dump_round_trips_through_json() {
        let mut m = Mandelbrot::default();
        m.zoom.x = 1e-30;
        m.high_precision_position = Some(complex_from_f64(-1.25, 0.03, 200));
        (m.antialiasing, m.samples) = (false, 5);
        m.sanitize();
        let json = to_json(&m);
        // The native viewer's format: what `rsfractal-gui state.json` reads.
        assert!(json.contains("\"high_precision_position\""), "{json}");
        let back = from_json(&json).unwrap();
        same_view(&back, &m);
        assert_eq!((back.width, back.height), (m.width, m.height));
        assert!(from_json("{\"zoom\": 3}").unwrap_err().contains("not a view"));
        assert!(from_json("").is_err());
    }
}
