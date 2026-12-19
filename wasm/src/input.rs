//! What the page's inputs are allowed to ask for. A number field hands over any
//! text at all — `min` and `max` only shape its spinner — and the renders run
//! on worker threads, where a panic aborts the thread and leaves the page
//! waiting forever, so every value is checked here before it reaches the view.

use std::ops::RangeInclusive;

use rsfractal_mandelbrot::antialias::MAX_SAMPLES;
use rsfractal_mandelbrot::mandelbrot::{
    BAILOUT_RANGE, DENSITY_RANGE, EXPONENT_RANGE, MAX_ITERATIONS, PERIOD_RANGE, WHEEL_ZOOM, turned,
};
use rsfractal_mandelbrot::shading::{LIGHT_HEIGHT_RANGE, SPECULAR_RANGE};
use rsfractal_mandelbrot::stripes::{STRIPE_DENSITY_RANGE, STRIPE_MEMORY_RANGE};

/// The widest view the controls can zoom out to: the whole set fits in a
/// sixteenth of it, and past it the f32 bases eventually overflow.
pub const MAX_HALF_WIDTH: f64 = 32.0;

/// The largest canvas a window can ask for, per side and in all: 8K UHD and
/// a little over. A frame takes four bytes a pixel in the wasm heap, which is a
/// gigabyte in all, and as much again for its copy on the page.
const MAX_SIDE: usize = 8192;
const MAX_AREA: f64 = (1 << 25) as f64;

/// A wheel's scroll, in pixels, for one line and for one page. A line as egui
/// counts it, so a notch zooms as far as it does in the native viewer.
const LINE: f64 = 40.0;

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

pub fn iterations(text: &str) -> Option<usize> {
    whole(text, 1..=MAX_ITERATIONS as u32).map(|n| n as usize)
}

pub fn bailout(text: &str) -> Option<f32> {
    within(text, BAILOUT_RANGE)
}

pub fn exponent(text: &str) -> Option<f32> {
    within(text, EXPONENT_RANGE)
}

/// Palette cycles per doubling of the count, or across the histogram.
pub fn density(text: &str) -> Option<f32> {
    within(text, DENSITY_RANGE)
}

/// Iterations per cycle.
pub fn period(text: &str) -> Option<u32> {
    whole(text, PERIOD_RANGE)
}

/// A phase, as a fraction of a cycle, from 0 up to 1.
pub fn phase(text: &str) -> Option<f32> {
    wrapped(text, 1.0)
}

/// Stripes per turn.
pub fn stripe_density(text: &str) -> Option<u32> {
    whole(text, STRIPE_DENSITY_RANGE)
}

/// The stripes' share of the colour, from 0 to 1.
pub fn stripe_blend(text: &str) -> Option<f32> {
    within(text, 0.0..=1.0)
}

/// About how many iterations the stripes average.
pub fn stripe_memory(text: &str) -> Option<f32> {
    within(text, STRIPE_MEMORY_RANGE)
}

/// Where the relief's light comes from, in degrees, from 0 up to 360.
pub fn light_angle(text: &str) -> Option<f32> {
    wrapped(text, 360.0)
}

/// The light's height over the relief.
pub fn light_height(text: &str) -> Option<f32> {
    within(text, LIGHT_HEIGHT_RANGE)
}

/// How much of the colour the relief's light and shade replace, from 0 to 1.
pub fn relief_strength(text: &str) -> Option<f32> {
    within(text, 0.0..=1.0)
}

/// The relief's highlight.
pub fn highlight(text: &str) -> Option<f32> {
    within(text, SPECULAR_RANGE)
}

/// Samples an anti-aliased view averages.
pub fn samples(text: &str) -> Option<usize> {
    whole(text, 1..=MAX_SAMPLES as u32).map(|n| n as usize)
}

/// The index of one of `count` palettes.
pub fn palette(text: &str, count: usize) -> Option<usize> {
    text.parse().ok().filter(|&index| index < count)
}

/// Degrees, within the rotation slider's half-turn either way.
pub fn degrees(text: &str) -> Option<f64> {
    let value = text.trim().parse::<f64>().ok().filter(|v| !v.is_nan())?;
    Some(value.clamp(-180.0, 180.0))
}

/// The factor a zoom of `factor` can still have without the view growing past
/// [`MAX_HALF_WIDTH`]. Zooming in is never limited here: the library stops at
/// its own floor.
pub fn capped_zoom(half_width: f64, factor: f64) -> f64 {
    if half_width * factor > MAX_HALF_WIDTH {
        (MAX_HALF_WIDTH / half_width).max(1.0).min(factor)
    } else {
        factor
    }
}

/// The zoom factor for a wheel event, as the native viewer zooms for a scroll
/// of the same length: down zooms out, up zooms in. `mode` is the event's
/// `deltaMode` — pixels, lines or pages — and `page` the page height.
pub fn wheel_zoom(delta_y: f64, mode: u32, page: f64) -> f64 {
    let pixels = delta_y
        * match mode {
            1 => LINE,
            2 => page,
            _ => 1.0,
        };
    let factor = WHEEL_ZOOM.powf(-pixels);
    if factor.is_finite() && factor > 0.0 {
        factor
    } else {
        1.0
    }
}

/// A media query that matches while the device pixel ratio is `ratio`, and
/// stops matching when it changes. None for a ratio no screen has.
pub fn density_query(ratio: f64) -> Option<String> {
    (ratio.is_finite() && ratio > 0.0).then(|| format!("(resolution: {ratio}dppx)"))
}

/// What the canvas is sized to.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Resolution {
    /// One pixel per CSS pixel of the window, as the native viewer renders one
    /// per point of its viewport.
    Window,
    /// One pixel per device pixel: sharper on a high-density screen, and as
    /// many times dearer as the density squared.
    Device,
    Fixed(usize, usize),
}

impl Resolution {
    pub const PRESETS: [(usize, usize); 7] = [
        (320, 180),
        (640, 360),
        (960, 540),
        (1280, 720),
        (1600, 900),
        (1920, 1080),
        (3840, 2160),
    ];

    /// Every choice, in the order the panel lists them.
    pub fn all() -> impl Iterator<Item = Self> {
        [Self::Window, Self::Device]
            .into_iter()
            .chain(Self::PRESETS.iter().map(|&(w, h)| Self::Fixed(w, h)))
    }

    /// The `<option>` value naming it.
    pub fn key(&self) -> String {
        match self {
            Self::Window => "window".into(),
            Self::Device => "device".into(),
            Self::Fixed(w, h) => format!("{w}x{h}"),
        }
    }

    pub fn label(&self) -> String {
        match self {
            Self::Window => "Window".into(),
            Self::Device => "Window, device pixels".into(),
            Self::Fixed(w, h) => format!("{w} × {h}"),
        }
    }

    pub fn parse(key: &str) -> Option<Self> {
        Self::all().find(|r| r.key() == key)
    }

    /// The canvas size for a window of `size` CSS pixels at `density` device
    /// pixels per CSS pixel.
    pub fn size(&self, size: (f64, f64), density: f64) -> (usize, usize) {
        let mut scale = match self {
            Self::Fixed(w, h) => return (*w, *h),
            Self::Window => 1.0,
            Self::Device if density.is_finite() && density > 0.0 => density,
            Self::Device => 1.0,
        };
        let area = size.0 * size.1 * scale * scale;
        if area > MAX_AREA {
            scale *= (MAX_AREA / area).sqrt();
        }
        let side = |v: f64| {
            let v = (v * scale).round();
            if v.is_finite() {
                (v as usize).clamp(1, MAX_SIDE)
            } else {
                1
            }
        };
        (side(size.0), side(size.1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stripe_settings_are_kept_in_range() {
        assert_eq!(stripe_density(" 7 "), Some(7));
        assert_eq!(stripe_density("6.6"), Some(7));
        assert_eq!(stripe_density("0"), Some(1));
        assert_eq!(stripe_density("1e9"), Some(32));
        assert_eq!(stripe_density("nan"), None);
        assert_eq!(stripe_blend("0.25"), Some(0.25));
        assert_eq!(stripe_blend("-1"), Some(0.0));
        assert_eq!(stripe_blend("inf"), Some(1.0));
        assert_eq!(stripe_blend("x"), None);
        assert_eq!(stripe_memory("24"), Some(24.0));
        assert_eq!(stripe_memory("0"), Some(1.0));
        assert_eq!(stripe_memory("1e9"), Some(4096.0));
        assert_eq!(stripe_memory("nan"), None);
    }

    #[test]
    fn shading_settings_are_kept_in_range() {
        assert_eq!(light_angle(" 30 "), Some(30.0));
        assert_eq!(light_angle("-90"), Some(270.0));
        assert_eq!(light_angle("720.5"), Some(0.5));
        assert_eq!(light_angle("360"), Some(0.0));
        assert_eq!(light_angle("-1e-7"), Some(0.0));
        assert_eq!(light_angle("inf"), None);
        assert_eq!(light_angle("east"), None);
        assert_eq!(light_height("2.5"), Some(2.5));
        assert_eq!(light_height("-1"), Some(*LIGHT_HEIGHT_RANGE.start()));
        assert_eq!(light_height("inf"), Some(*LIGHT_HEIGHT_RANGE.end()));
        assert_eq!(light_height("nan"), None);
        assert_eq!(relief_strength("0.4"), Some(0.4));
        assert_eq!(relief_strength("2"), Some(1.0));
        assert_eq!(relief_strength("-inf"), Some(0.0));
        assert_eq!(relief_strength(""), None);
        assert_eq!(highlight("0.5"), Some(0.5));
        assert_eq!(highlight("1e9"), Some(*SPECULAR_RANGE.end()));
        assert_eq!(highlight("-3"), Some(0.0));
        assert_eq!(highlight("x"), None);
    }

    #[test]
    fn iteration_caps_are_whole_and_bounded() {
        assert_eq!(iterations("1000"), Some(1000));
        assert_eq!(iterations(" 2.6 "), Some(3));
        assert_eq!(iterations("0"), Some(1));
        assert_eq!(iterations("-5"), Some(1));
        assert_eq!(iterations("1e12"), Some(MAX_ITERATIONS));
        assert_eq!(iterations("inf"), Some(MAX_ITERATIONS));
        assert_eq!(iterations("NaN"), None);
        assert_eq!(iterations(""), None);
    }

    #[test]
    fn bailouts_stay_where_f32_can_colour_them() {
        assert_eq!(bailout("65536"), Some(65536.0));
        assert_eq!(bailout("2"), Some(4.0));
        assert_eq!(bailout("1e300"), Some(1e18));
        assert_eq!(bailout("-inf"), Some(4.0));
        assert_eq!(bailout("nan"), None);
        // One step past the bailout, |z|² is still finite.
        let z2 = (1e18f32 + 2.0) * (1e18f32 + 2.0);
        assert!(z2.is_finite());
    }

    #[test]
    fn exponents_and_angles_are_kept_in_range() {
        assert_eq!(exponent("1.5"), Some(1.5));
        assert_eq!(exponent("0"), Some(0.1));
        assert_eq!(exponent("99"), Some(5.0));
        assert_eq!(exponent("x"), None);
        assert_eq!(degrees("90"), Some(90.0));
        assert_eq!(degrees("190"), Some(180.0));
        assert_eq!(degrees("-inf"), Some(-180.0));
        assert_eq!(degrees("nan"), None);
    }

    #[test]
    fn densities_and_phases_are_kept_in_range() {
        assert_eq!(density("0.25"), Some(0.25));
        assert_eq!(density("0"), Some(*DENSITY_RANGE.start()));
        assert_eq!(density("1e9"), Some(*DENSITY_RANGE.end()));
        assert_eq!(density("-inf"), Some(*DENSITY_RANGE.start()));
        assert_eq!(density("nan"), None);
        assert_eq!(phase(" 0.5 "), Some(0.5));
        assert_eq!(phase("-3.25"), Some(0.75));
        assert_eq!(phase("1"), Some(0.0));
        assert_eq!(phase("-1e-12"), Some(0.0));
        assert_eq!(phase("inf"), None);
        assert_eq!(phase("x"), None);
    }

    #[test]
    fn periods_are_whole_and_kept_in_range() {
        assert_eq!(period("64"), Some(64));
        assert_eq!(period(" 2.6 "), Some(3));
        assert_eq!(period("0"), Some(1));
        assert_eq!(period("-5"), Some(1));
        assert_eq!(period("1e30"), Some(*PERIOD_RANGE.end()));
        assert_eq!(period("nan"), None);
        assert_eq!(period("x"), None);
    }

    #[test]
    fn sample_counts_are_whole_and_kept_in_range() {
        assert_eq!(samples("16"), Some(16));
        assert_eq!(samples(" 2.6 "), Some(3));
        assert_eq!(samples("0"), Some(1));
        assert_eq!(samples("1e9"), Some(MAX_SAMPLES));
        assert_eq!(samples("-inf"), Some(1));
        assert_eq!(samples("nan"), None);
        assert_eq!(samples("many"), None);
    }

    #[test]
    fn a_palette_is_one_of_those_listed() {
        assert_eq!(palette("0", 3), Some(0));
        assert_eq!(palette("2", 3), Some(2));
        assert_eq!(palette("3", 3), None);
        assert_eq!(palette("-1", 3), None);
        assert_eq!(palette("one", 3), None);
        assert_eq!(palette("0", 0), None);
    }

    #[test]
    fn zooming_out_stops_at_the_widest_view() {
        assert_eq!(capped_zoom(2.0, 4.0), 4.0);
        assert_eq!(capped_zoom(16.0, 4.0), 2.0);
        assert_eq!(capped_zoom(MAX_HALF_WIDTH, 4.0), 1.0);
        // A view already past it, from a state file, is not dragged back in.
        assert_eq!(capped_zoom(100.0, 4.0), 1.0);
        assert_eq!(capped_zoom(100.0, 0.25), 0.25);
    }

    #[test]
    fn a_wheel_notch_zooms_as_far_as_in_the_native_viewer() {
        let notch = wheel_zoom(-1.0, 1, 800.0);
        assert!((notch - 0.997f64.powf(40.0)).abs() < 1e-12);
        assert!(wheel_zoom(100.0, 0, 800.0) > 1.0);
        assert_eq!(wheel_zoom(0.0, 0, 800.0), 1.0);
        assert_eq!(wheel_zoom(f64::NAN, 0, 800.0), 1.0);
        assert_eq!(wheel_zoom(1e6, 2, 800.0), 1.0);
    }

    #[test]
    fn the_density_query_names_the_ratio_as_css_reads_it() {
        assert_eq!(density_query(2.0).as_deref(), Some("(resolution: 2dppx)"));
        // Fractional, as browser zoom makes it: written out in full, with no
        // exponent, which CSS would not read.
        assert_eq!(density_query(1.25).as_deref(), Some("(resolution: 1.25dppx)"));
        assert_eq!(
            density_query(1.100000023841858).as_deref(),
            Some("(resolution: 1.100000023841858dppx)")
        );
        assert_eq!(density_query(1e-7).as_deref(), Some("(resolution: 0.0000001dppx)"));
        for nonsense in [0.0, -1.0, f64::NAN, f64::INFINITY] {
            assert_eq!(density_query(nonsense), None, "{nonsense}");
        }
    }

    #[test]
    fn resolutions_round_trip_and_size_the_canvas() {
        for r in Resolution::all() {
            assert_eq!(Resolution::parse(&r.key()), Some(r));
        }
        assert_eq!(Resolution::parse("12x"), None);
        let labels: Vec<String> = Resolution::all().map(|r| r.label()).collect();
        assert_eq!(labels[..3], ["Window", "Window, device pixels", "320 × 180"]);
        let window = (1512.4, 982.6);
        assert_eq!(Resolution::Window.size(window, 2.0), (1512, 983));
        assert_eq!(Resolution::Device.size(window, 2.0), (3025, 1965));
        assert_eq!(Resolution::Device.size(window, f64::NAN), (1512, 983));
        assert_eq!(Resolution::Fixed(640, 360).size(window, 2.0), (640, 360));
        assert_eq!(Resolution::Window.size((0.0, f64::INFINITY), 1.0), (1, 1));
        assert_eq!(Resolution::Device.size((1e5, 10.0), 3.0), (MAX_SIDE, 30));
        // 8K UHD fits; a window a little larger at two device pixels a point
        // is held to the area cap, keeping its shape.
        assert_eq!(Resolution::Device.size((3840.0, 2160.0), 2.0), (7680, 4320));
        let (w, h) = Resolution::Device.size((4096.0, 2304.0), 2.0);
        assert!(w < 8192 && (w * h) as f64 <= MAX_AREA * 1.001);
        assert!(((w as f64 / h as f64) - 4096.0 / 2304.0).abs() < 1e-3);
    }
}
