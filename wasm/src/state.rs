//! Views as links (the URL fragment) and as `state.json`, the native viewer's debug dump.
//!
//! A link holds a deep centre exactly, in hexadecimal. A long decimal one is only read as an f64: dashu's decimal
//! conversion would make the download much larger.

use std::ops::RangeInclusive;
use std::str::FromStr;

use dashu::complex::CBig;
use dashu::float::FBig;
use rsfractal_mandelbrot::mandelbrot::{
    Coloring, DENSITY_RANGE, EXPONENT_RANGE, Mandelbrot, Mapping, PERIOD_RANGE, Rendering,
};
use rsfractal_mandelbrot::vector::Vector;

/// The fragment, without its `#`.
pub fn to_link(m: &Mandelbrot) -> String {
    let default = Mandelbrot::default();
    let (re, im) = match &m.high_precision_position {
        Some(exact) => (format!("{:x}", exact.re()), format!("{:x}", exact.im())),
        None => (m.position.x.to_string(), m.position.y.to_string()),
    };
    let mut fields = vec![("re", re), ("im", im), ("zoom", format!("{:e}", m.zoom.x))];
    if m.rotation != default.rotation {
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
    if m.reverse != default.reverse {
        fields.push(("rev", switch(m.reverse)));
    }
    // `from_link` reads an exponent with no mapping as the budget's.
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
    let (shading, default_shading) = (&m.shading, &default.shading);
    if shading.distance != default_shading.distance {
        fields.push(("distance", switch(shading.distance)));
    }
    if shading.relief != default_shading.relief {
        fields.push(("relief", switch(shading.relief)));
    }
    if shading.relief {
        for (key, value, default) in [
            ("light", shading.light_angle, default_shading.light_angle),
            ("height", shading.light_height, default_shading.light_height),
            ("strength", shading.relief_strength, default_shading.relief_strength),
            ("highlight", shading.specular, default_shading.specular),
        ] {
            if value != default {
                fields.push((key, value.to_string()));
            }
        }
    }
    if m.stripes.enabled {
        fields.extend([
            ("stripes", m.stripes.density.to_string()),
            ("blend", m.stripes.blend.to_string()),
            ("memory", m.stripes.memory.to_string()),
        ]);
    }
    fields.push(("bailout", m.bailout.to_string()));
    if m.antialiasing != default.antialiasing {
        fields.push(("aa", switch(m.antialiasing)));
    }
    if m.samples != default.samples {
        fields.push(("samples", m.samples.to_string()));
    }
    fields
        .iter()
        .map(|(key, value)| format!("{key}={value}"))
        .collect::<Vec<_>>()
        .join("&")
}

/// `None` if the fragment holds no field of a view. Missing fields take their defaults.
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
            "iter" => m.max_iterations = whole(value).ok_or_else(bad)? as usize,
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
            "phase" => m.phase = finite(value).ok_or_else(bad)?,
            // `sanitize` would turn 0 into the default.
            "period" => m.period = whole(value).ok_or_else(bad)?.max(*PERIOD_RANGE.start()),
            "rev" => m.reverse = flag(value).ok_or_else(bad)?,
            "stripes" => {
                m.stripes.density = whole(value).ok_or_else(bad)?;
                m.stripes.enabled = true;
            }
            "distance" => m.shading.distance = flag(value).ok_or_else(bad)?,
            "relief" => m.shading.relief = flag(value).ok_or_else(bad)?,
            "light" => m.shading.light_angle = finite(value).ok_or_else(bad)?,
            "height" => m.shading.light_height = real(value).ok_or_else(bad)?,
            "strength" => m.shading.relief_strength = real(value).ok_or_else(bad)?,
            "highlight" => m.shading.specular = real(value).ok_or_else(bad)?,
            "blend" => m.stripes.blend = real(value).ok_or_else(bad)?,
            "memory" => m.stripes.memory = real(value).ok_or_else(bad)?,
            "bailout" => m.bailout = real(value).ok_or_else(bad)?,
            "aa" => m.antialiasing = flag(value).ok_or_else(bad)?,
            "samples" => m.samples = whole(value).ok_or_else(bad)? as usize,
            // An unrelated fragment, or a field from a later version.
            _ => continue,
        }
        named = true;
    }
    if !named {
        return Ok(None);
    }
    // `to_link` names every mapping but the budget's, and old links name none.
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

enum Coordinate {
    Exact(FBig),
    Plain(f32),
}

/// An f32 never needs more significant digits than this.
const F32_DIGITS: usize = 9;

impl Coordinate {
    /// A decimal is read as an f32 if it is short enough to be one, else as an f64.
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
            // Cannot fail: `Plain` is always finite.
            Self::Plain(v) => FBig::try_from(v).unwrap_or(FBig::ZERO),
        }
    }
}

fn clip(text: &str) -> String {
    const SHOWN: usize = 40;
    match text.char_indices().nth(SHOWN) {
        Some((end, _)) => format!("{}…", &text[..end]),
        None => text.to_string(),
    }
}

fn switch(on: bool) -> String {
    u8::from(on).to_string()
}

fn flag(text: &str) -> Option<bool> {
    match text {
        "0" => Some(false),
        "1" => Some(true),
        _ => None,
    }
}

/// Any number but NaN: `sanitize` clamps the rest.
fn real(text: &str) -> Option<f32> {
    text.trim().parse::<f32>().ok().filter(|v| !v.is_nan())
}

/// For settings that `sanitize` does not clamp to the panel's range, or resets at zero.
fn within(text: &str, range: RangeInclusive<f32>) -> Option<f32> {
    real(text).map(|v| v.clamp(*range.start(), *range.end()))
}

/// For settings that `sanitize` wraps.
fn finite(text: &str) -> Option<f32> {
    real(text).filter(|v| v.is_finite())
}

fn whole(text: &str) -> Option<u32> {
    let value = text.trim().parse::<f64>().ok().filter(|v| !v.is_nan())?;
    Some(value.round() as u32)
}

fn number(text: &str) -> Option<f64> {
    text.parse::<f64>().ok().filter(|v| v.is_finite())
}

/// Keeps the last link, so that the page ignores its own changes to the address.
pub struct Address {
    last: String,
}

impl Address {
    pub fn new() -> Self {
        Self {
            last: to_link(&Mandelbrot::default()),
        }
    }

    pub fn write(&mut self, link: String) -> Option<String> {
        (self.last != link).then(|| {
            let fragment = format!("#{link}");
            self.last = link;
            fragment
        })
    }

    /// `fragment` must be unescaped. `None` if it names no view, or the one already shown.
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

pub fn to_json(m: &Mandelbrot) -> String {
    m.save_state()
}

pub fn from_json(text: &str) -> Result<Mandelbrot, String> {
    Mandelbrot::load_state(text).map_err(|e| format!("The file is not a view this page can read: {e}."))
}

#[cfg(test)]
mod tests {
    use super::*;
    use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
    use rsfractal_mandelbrot::mandelbrot::BAILOUT_RANGE;
    use rsfractal_mandelbrot::perturbation::complex_from_f64;
    use rsfractal_mandelbrot::shading::Shading;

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

        m.shading.relief = false;
        same_view(&reloaded(&m), &Mandelbrot::default());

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
    }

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
        // Only characters a URL fragment holds unescaped.
        assert!(
            link.bytes().all(|b| b.is_ascii_alphanumeric() || b"=&.-+".contains(&b)),
            "{link}"
        );
    }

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
        let old = from_link("#re=-0.5&im=0&zoom=2e0&exp=0.7").unwrap().unwrap();
        assert_eq!((old.mapping, old.exponent), (Mapping::Budget, 0.7));
        assert!(from_link("#re=0&im=0&zoom=1&map=Spiral").is_err());
    }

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
        let dump = to_json(&m);
        assert!(link.len() * 3 < dump.len(), "{link} against {dump}");

        for (re, im) in [(0.0, 1.0), (-1.5, 0.0), (0.0, 0.0)] {
            m.high_precision_position = Some(complex_from_f64(re, im, 400));
            m.sanitize();
            same_view(&reloaded(&m), &m);
        }
    }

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
        let shallow = from_link("re=-0.7436439&im=+0.1318259&zoom=1e-3").unwrap().unwrap();
        assert!(shallow.high_precision_position.is_none());
        assert_eq!((shallow.position.x, shallow.position.y), (-0.743_643_9, 0.131_825_9));
    }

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
        assert_eq!((on.antialiasing, on.samples), (true, MAX_SAMPLES));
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
        let minimal = from_link("re=-0.5&im=0&zoom=2").unwrap().unwrap();
        same_view(&minimal, &m);
    }

    #[test]
    fn fragments_that_are_not_views_are_passed_over() {
        assert!(from_link("").unwrap().is_none());
        assert!(from_link("#").unwrap().is_none());
        assert!(from_link("#section-2").unwrap().is_none());
        assert!(from_link("#utm=x&&").unwrap().is_none());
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
            // Underflows to zero.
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
            ("re=0&im=0&light=nan", "light"),
            ("re=0&im=0&height=x", "height"),
            ("re=0&im=0&strength=", "strength"),
            ("re=0&im=0&highlight=-", "highlight"),
            ("re=0&im=0&samples=x", "samples"),
            ("re=0&im=0&distance=yes", "distance"),
            ("re=0&im=0&relief=", "relief"),
            ("re=0&im=0&aa=yes", "aa"),
            ("re=0&im=0&aa=", "aa"),
        ] {
            let error = from_link(link).unwrap_err();
            assert!(error.contains(&format!("link's {field} ")), "{link}: {error}");
        }
        assert!(from_link("re=0.25").unwrap_err().contains("half"));
        let error = from_link(&format!("re=0x1.{}q&im=0", "f".repeat(500))).unwrap_err();
        assert!(error.len() < 120 && error.ends_with("…\"."), "{error}");
        assert!(from_link("im=0x1p-3").unwrap_err().contains("half"));
    }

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

        // Trimmed to the precision the deepest zoom needs.
        let long = format!("re=0x1.{}p-1&im=0.25&zoom=1e-20", "5".repeat(2000));
        let m = from_link(&long).unwrap().unwrap();
        let exact = m.high_precision_position.unwrap();
        assert!(exact.precision() < 2000 * 4, "{}", exact.precision());
        assert_eq!(exact.im().to_f64().value(), 0.25);
    }

    #[test]
    fn numbers_are_brought_into_range() {
        let read = |field: &str| from_link(field).unwrap().unwrap();
        assert_eq!(read("blend= 0.25 ").stripes.blend, 0.25);
        assert_eq!(read("bailout=-inf").bailout, 4.0);
        assert_eq!(read("bailout=1e300").bailout, 1e18);
        assert_eq!(read("stripes= 2.6 ").stripes.density, 3);
        assert_eq!(read("stripes=-5").stripes.density, 1);
        assert_eq!(read("stripes=inf").stripes.density, 32);
        assert_eq!(read("light= 30 ").shading.light_angle, 30.0);
        assert_eq!(read("light=-90").shading.light_angle, 270.0);
        assert_eq!(read("light=360").shading.light_angle, 0.0);
        assert_eq!(read("light=-1e-7").shading.light_angle, 0.0);
        assert_eq!(read("phase=-0.25").phase, 0.75);
        for endless in ["light=inf", "phase=-inf"] {
            assert!(from_link(endless).is_err(), "{endless}");
        }
        assert_eq!((read("exp=0").exponent, read("exp=8").exponent), (0.1, 5.0));
        assert_eq!(
            (read("density=0").density, read("density=inf").density),
            (1.0 / 1024.0, 64.0)
        );
        assert_eq!((read("period=-3").period, read("period=inf").period), (1, 1 << 22));
        let numbers =
            "iter exp density phase period stripes light height strength highlight blend memory bailout samples";
        for field in numbers.split(' ') {
            for nonsense in ["nan", "", "east", "1x"] {
                assert!(from_link(&format!("{field}={nonsense}")).is_err(), "{field}={nonsense}");
            }
        }
        // |z|² one step past the largest bailout must be finite.
        let z2 = (*BAILOUT_RANGE.end() + 2.0) * (*BAILOUT_RANGE.end() + 2.0);
        assert!(z2.is_finite());
    }

    #[test]
    fn the_address_is_written_only_as_the_view_changes() {
        let home = to_link(&Mandelbrot::default());
        let mut address = Address::new();
        assert_eq!(address.write(home), None);
        let mut m = Mandelbrot::default();
        m.zoom.x = 0.5;
        let link = to_link(&m);
        assert_eq!(address.write(link.clone()), Some(format!("#{link}")));
        assert_eq!(address.write(link.clone()), None);
        assert_eq!(address.follow(&format!("#{link}")).map(|m| m.is_some()), Ok(false));
    }

    #[test]
    fn the_address_follows_links_to_other_views() {
        let mut address = Address::new();
        let followed = address.follow("#re=-1&im=0&zoom=0.25").unwrap().unwrap();
        assert_eq!((followed.position.x, followed.zoom.x), (-1.0, 0.25));
        assert!(address.follow("re=-1&im=0&zoom=0.25").unwrap().is_none());
        assert_eq!(address.write("re=-1&im=0&zoom=0.25".into()), None);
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
        assert!(json.contains("\"high_precision_position\""), "{json}");
        let back = from_json(&json).unwrap();
        same_view(&back, &m);
        assert_eq!((back.width, back.height), (m.width, m.height));
        assert!(from_json("{\"zoom\": 3}").unwrap_err().contains("not a view"));
        assert!(from_json("").is_err());
    }
}
