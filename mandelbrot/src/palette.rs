//! The palettes [`Coloring::Palette`](crate::mandelbrot::Coloring::Palette)
//! picks from, by index into [`all`].
//!
//! The first three are the originals, colorgrad's Catmull-Rom gradients
//! through html colours, and draw what they always drew. The rest are
//! designed in Oklch, mostly at the most chroma sRGB can show at each stop's
//! lightness and hue, and run through a Catmull-Rom spline in Oklab. A cyclic
//! one is a closed loop, its end meeting its start in colour and in slope, so a
//! cyclic mapping goes round and round it without a seam; any other is a ramp,
//! which a cyclic mapping runs there and back.
//!
//! Appended to, never reordered: dumps and links name a palette by its index.

use std::sync::LazyLock;

use colorgrad::{CatmullRomGradient, Color, Gradient, GradientBuilder};

use crate::gamut;

/// Colours in each palette's [`Palette::preview`].
pub const PREVIEW_SIZE: usize = 64;

/// The palette a new view is drawn in: Ultra.
pub const DEFAULT: usize = 3;

pub struct Palette {
    pub name: &'static str,
    /// Its end meets its start, in colour and in slope: a cyclic mapping goes
    /// round it rather than there and back.
    pub cyclic: bool,
    ramp: Ramp,
    preview: Vec<[u8; 4]>,
}

enum Ramp {
    Gradient(CatmullRomGradient),
    Spline(Spline),
}

/// Every palette, in the order dumps and links number them.
pub fn all() -> &'static [Palette] {
    static PALETTES: LazyLock<Vec<Palette>> = LazyLock::new(build);
    &PALETTES
}

impl Palette {
    /// The palette's own colour at `t` in [0, 1], which sRGB need not be able
    /// to show.
    pub fn at(&self, t: f32) -> Color {
        match &self.ramp {
            Ramp::Gradient(gradient) => gradient.at(t),
            Ramp::Spline(spline) => {
                let [r, g, b] = gamut::linear_srgb(spline.at(t as f64));
                Color::from_linear_rgba(r as f32, g as f32, b as f32, 1.0)
            }
        }
    }

    /// [`Self::at`] as sRGB shows it, gamut-mapped where it cannot.
    pub fn color(&self, t: f32) -> Color {
        gamut::into_srgb(self.at(t))
    }

    /// The palette at [`PREVIEW_SIZE`] evenly spaced points from start to end,
    /// as sRGB bytes: enough for a swatch.
    pub fn preview(&self) -> &[[u8; 4]] {
        &self.preview
    }
}

/// A stop's colour.
#[derive(Clone, Copy)]
enum Stop {
    /// Oklch: lightness, chroma and hue in degrees.
    Lch(f64, f64, f64),
    /// Oklch at a share of the most chroma sRGB can show at this lightness
    /// and hue.
    Vivid(f64, f64, f64),
    /// The most chroma sRGB can show at this hue in degrees, at whatever
    /// lightness that is: its most vivid colour.
    Cusp(f64),
}

impl Stop {
    fn oklab(self) -> [f64; 3] {
        let polar = |l: f64, c: f64, h: f64| {
            let (sin, cos) = h.to_radians().sin_cos();
            [l, c * cos, c * sin]
        };
        match self {
            Stop::Lch(l, c, h) => polar(l, c, h),
            Stop::Vivid(l, share, h) => polar(l, share * max_chroma(l, h), h),
            Stop::Cusp(h) => {
                let l = cusp(h);
                polar(l, max_chroma(l, h), h)
            }
        }
    }
}

/// The most Oklch chroma sRGB can show at lightness `l` and hue `h` degrees.
pub fn max_chroma(l: f64, h: f64) -> f64 {
    let (sin, cos) = h.to_radians().sin_cos();
    let (mut inside, mut outside) = (0.0, 0.5);
    for _ in 0..40 {
        let chroma = 0.5 * (inside + outside);
        if gamut::in_gamut(gamut::linear_srgb([l, chroma * cos, chroma * sin])) {
            inside = chroma;
        } else {
            outside = chroma;
        }
    }
    inside
}

/// The lightness at which sRGB shows the most chroma at hue `h` degrees: the
/// tip of the gamut's slice at that hue, found by golden-section search, the
/// most chroma rising and then falling with lightness.
pub fn cusp(h: f64) -> f64 {
    let ratio = (5f64.sqrt() - 1.0) / 2.0;
    let (mut low, mut high) = (0.0, 1.0);
    while high - low > 1e-9 {
        let (a, b) = (high - ratio * (high - low), low + ratio * (high - low));
        if max_chroma(a, h) < max_chroma(b, h) {
            low = a;
        } else {
            high = b;
        }
    }
    0.5 * (low + high)
}

/// A cubic Hermite spline through Oklab knots, its tangents the slope of the
/// parabola through each knot and its neighbours: Catmull-Rom, for knots
/// unevenly spaced. Closed for a cyclic palette, whose last knot runs on into
/// its first; for a ramp the end tangents are the end segments' slopes.
struct Spline {
    /// Position in [0, 1], increasing, and the colour there.
    knots: Vec<(f64, [f64; 3])>,
    tangents: Vec<[f64; 3]>,
    cyclic: bool,
}

impl Spline {
    fn new(knots: Vec<(f64, [f64; 3])>, cyclic: bool) -> Self {
        let n = knots.len();
        assert!(n >= 2 && knots.windows(2).all(|w| w[0].0 < w[1].0));
        let slope =
            |(p0, v0): (f64, [f64; 3]), (p1, v1): (f64, [f64; 3])| [0, 1, 2].map(|c| (v1[c] - v0[c]) / (p1 - p0));
        let tangents = (0..n)
            .map(|i| {
                let (before, after) = match (cyclic, i) {
                    (true, _) => (wrapped(&knots, i as isize - 1), wrapped(&knots, i as isize + 1)),
                    (false, 0) => return slope(knots[0], knots[1]),
                    (false, i) if i == n - 1 => return slope(knots[n - 2], knots[n - 1]),
                    (false, i) => (knots[i - 1], knots[i + 1]),
                };
                let (here, d0, d1) = (knots[i], slope(before, knots[i]), slope(knots[i], after));
                let (h0, h1) = (here.0 - before.0, after.0 - here.0);
                [0, 1, 2].map(|c| (h1 * d0[c] + h0 * d1[c]) / (h0 + h1))
            })
            .collect();
        Self {
            knots,
            tangents,
            cyclic,
        }
    }

    fn at(&self, t: f64) -> [f64; 3] {
        let n = self.knots.len();
        let (i, t) = if self.cyclic {
            let t = t.rem_euclid(1.0);
            match self.knots.iter().rposition(|knot| knot.0 <= t) {
                Some(i) => (i, t),
                // Before the first knot is the end of the loop's last segment.
                None => (n - 1, t + 1.0),
            }
        } else {
            let t = t.clamp(0.0, 1.0);
            (self.knots[..n - 1].iter().rposition(|knot| knot.0 <= t).unwrap_or(0), t)
        };
        let (p0, v0) = self.knots[i];
        let (p1, v1) = wrapped(&self.knots, i as isize + 1);
        let h = p1 - p0;
        let s = (t - p0) / h;
        let (s2, s3) = (s * s, s * s * s);
        let (h00, h10, h01, h11) = (
            2.0 * s3 - 3.0 * s2 + 1.0,
            s3 - 2.0 * s2 + s,
            3.0 * s2 - 2.0 * s3,
            s3 - s2,
        );
        let (m0, m1) = (self.tangents[i], self.tangents[(i + 1) % n]);
        [0, 1, 2].map(|c| h00 * v0[c] + h10 * h * m0[c] + h01 * v1[c] + h11 * h * m1[c])
    }
}

/// Knot `k` of a closed loop, indices past either end running on round it
/// with their positions a whole turn on.
fn wrapped(knots: &[(f64, [f64; 3])], k: isize) -> (f64, [f64; 3]) {
    let n = knots.len() as isize;
    let (p, v) = knots[k.rem_euclid(n) as usize];
    (p + k.div_euclid(n) as f64, v)
}

/// A palette whose stops are evenly spaced from 0 to 1 for a ramp, or round
/// the loop from 0 for a cyclic one, whose last runs back into the first.
fn evenly(name: &'static str, cyclic: bool, stops: &[Stop]) -> Palette {
    let gaps = if cyclic { stops.len() } else { stops.len() - 1 };
    let placed = stops.iter().enumerate().map(|(i, &s)| (i as f64 / gaps as f64, s));
    spline(name, cyclic, placed.collect())
}

fn spline(name: &'static str, cyclic: bool, stops: Vec<(f64, Stop)>) -> Palette {
    let knots = stops.into_iter().map(|(at, stop)| (at, stop.oklab())).collect();
    palette(name, cyclic, Ramp::Spline(Spline::new(knots, cyclic)))
}

fn palette(name: &'static str, cyclic: bool, ramp: Ramp) -> Palette {
    let mut palette = Palette {
        name,
        cyclic,
        ramp,
        preview: Vec::new(),
    };
    palette.preview = (0..PREVIEW_SIZE)
        .map(|i| palette.color(i as f32 / (PREVIEW_SIZE - 1) as f32).to_rgba8())
        .collect();
    palette
}

fn build() -> Vec<Palette> {
    use Stop::{Cusp, Lch, Vivid};
    let gradient = |name: &'static str, colours: &[&str]| {
        let gradient = GradientBuilder::new()
            .html_colors(colours)
            .mode(colorgrad::BlendMode::Oklab)
            .build::<CatmullRomGradient>()
            .expect("a palette's own colours");
        palette(name, false, Ramp::Gradient(gradient))
    };
    vec![
        gradient("Rust", &["#3e0000", "#6b1d09", "#9a542e", "#bf935c", "#d0c8a8"]),
        gradient("Cold Teal", &["#1B3A4B", "#3D6B7E", "#71C9CE", "#A6E3E9", "#E3FDFD"]),
        gradient("Sunset", &["#F9ED69", "#F08A5D", "#B83B5E", "#6A2C70"]),
        // Ultra Fractal's default gradient, the classic: deep blue through
        // white to orange and into black, and round again.
        spline(
            "Ultra",
            true,
            vec![
                (0.0, Vivid(0.27, 1.0, 264.0)),
                (0.16, Vivid(0.55, 0.95, 255.0)),
                (0.42, Lch(0.97, 0.03, 200.0)),
                (0.6425, Vivid(0.79, 1.0, 68.0)),
                (0.8575, Lch(0.08, 0.02, 60.0)),
            ],
        ),
        evenly(
            "Fire",
            false,
            &[
                Lch(0.05, 0.0, 30.0),
                Vivid(0.36, 1.0, 27.0),
                Vivid(0.58, 1.0, 34.0),
                Vivid(0.74, 1.0, 56.0),
                Vivid(0.90, 1.0, 98.0),
                Lch(0.99, 0.03, 100.0),
            ],
        ),
        evenly(
            "Ice",
            false,
            &[
                Vivid(0.14, 0.8, 268.0),
                Vivid(0.42, 1.0, 264.0),
                Vivid(0.64, 1.0, 245.0),
                Vivid(0.84, 1.0, 215.0),
                Lch(0.99, 0.01, 210.0),
            ],
        ),
        evenly(
            "Ocean",
            true,
            &[
                Vivid(0.18, 1.0, 262.0),
                Vivid(0.42, 1.0, 245.0),
                Vivid(0.66, 1.0, 205.0),
                Vivid(0.84, 1.0, 180.0),
                Vivid(0.95, 0.5, 170.0),
                Vivid(0.62, 1.0, 225.0),
            ],
        ),
        evenly(
            "Dusk",
            false,
            &[
                Vivid(0.18, 1.0, 285.0),
                Vivid(0.42, 1.0, 320.0),
                Vivid(0.60, 1.0, 10.0),
                Vivid(0.73, 1.0, 45.0),
                Vivid(0.88, 1.0, 85.0),
                Lch(0.98, 0.04, 95.0),
            ],
        ),
        evenly(
            "Neon",
            true,
            &[
                Lch(0.10, 0.04, 290.0),
                Vivid(0.50, 1.0, 266.0),
                Vivid(0.88, 1.0, 195.0),
                Lch(0.12, 0.05, 300.0),
                Vivid(0.64, 1.0, 330.0),
                Vivid(0.88, 0.8, 350.0),
            ],
        ),
        evenly(
            "Rainbow",
            true,
            &(0..12)
                .map(|i| Vivid(0.72, 1.0, 29.0 + 30.0 * i as f64))
                .collect::<Vec<_>>(),
        ),
        evenly(
            "Pastel",
            true,
            &(0..8)
                .map(|i| Vivid(0.88, 0.7, 20.0 + 45.0 * i as f64))
                .collect::<Vec<_>>(),
        ),
        evenly("Monochrome", false, &[Lch(0.0, 0.0, 0.0), Lch(1.0, 0.0, 0.0)]),
        evenly(
            "Gold",
            false,
            &[
                Vivid(0.16, 0.8, 45.0),
                Vivid(0.45, 1.0, 58.0),
                Vivid(0.72, 1.0, 75.0),
                Vivid(0.88, 1.0, 92.0),
                Lch(0.98, 0.05, 100.0),
            ],
        ),
        // Every colour at its most vivid, each nearly the opposite of the
        // last: five turns of the hue wheel in a cycle.
        evenly(
            "Psychedelic",
            true,
            &(0..12).map(|i| Cusp(29.0 + 150.0 * i as f64)).collect::<Vec<_>>(),
        ),
        evenly(
            "Aurora",
            true,
            &[
                Vivid(0.16, 0.9, 285.0),
                Vivid(0.55, 1.0, 165.0),
                Vivid(0.85, 1.0, 145.0),
                Vivid(0.68, 1.0, 195.0),
                Vivid(0.48, 1.0, 300.0),
            ],
        ),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Dumps and links name a palette by its index, so the list only grows.
    #[test]
    fn the_list_keeps_its_order() {
        let names: Vec<_> = all().iter().map(|p| p.name).collect();
        assert_eq!(
            names,
            [
                "Rust",
                "Cold Teal",
                "Sunset",
                "Ultra",
                "Fire",
                "Ice",
                "Ocean",
                "Dusk",
                "Neon",
                "Rainbow",
                "Pastel",
                "Monochrome",
                "Gold",
                "Psychedelic",
                "Aurora",
            ]
        );
        assert_eq!(all()[DEFAULT].name, "Ultra");
    }

    /// The first three draw what they drew before there were more: colorgrad's
    /// gradients through the same colours, to the bit.
    #[test]
    fn the_originals_are_unchanged() {
        for (palette, colours) in all().iter().zip([
            &["#3e0000", "#6b1d09", "#9a542e", "#bf935c", "#d0c8a8"][..],
            &["#1B3A4B", "#3D6B7E", "#71C9CE", "#A6E3E9", "#E3FDFD"],
            &["#F9ED69", "#F08A5D", "#B83B5E", "#6A2C70"],
        ]) {
            let gradient = GradientBuilder::new()
                .html_colors(colours)
                .mode(colorgrad::BlendMode::Oklab)
                .build::<CatmullRomGradient>()
                .unwrap();
            assert!(!palette.cyclic);
            for i in 0..=1000 {
                let t = i as f32 / 1000.0;
                let (a, b) = (palette.at(t), gradient.at(t));
                assert_eq!([a.r, a.g, a.b, a.a], [b.r, b.g, b.b, b.a], "{} at {t}", palette.name);
            }
        }
    }

    /// A cyclic palette's end is its start, and it leaves the join as steeply
    /// as it arrives: no seam, in colour or in slope, however often a cyclic
    /// mapping goes round. A ramp's ends differ: it runs there and back.
    #[test]
    fn a_cyclic_palette_has_no_seam() {
        let oklab = |palette: &Palette, t: f64| match &palette.ramp {
            Ramp::Spline(spline) => spline.at(t),
            Ramp::Gradient(_) => unreachable!("the gradients are ramps"),
        };
        let mut cyclic = 0;
        for palette in all().iter().filter(|p| matches!(p.ramp, Ramp::Spline(_))) {
            let (start, end) = (oklab(palette, 0.0), oklab(palette, 1.0));
            let apart = (0..3).map(|c| (start[c] - end[c]).abs()).fold(0.0, f64::max);
            if !palette.cyclic {
                assert!(apart > 0.1, "{}: a ramp from one colour to another", palette.name);
                continue;
            }
            cyclic += 1;
            assert!(apart < 1e-12, "{}: {start:?} against {end:?}", palette.name);
            let h = 1e-6;
            let (after, before) = (oklab(palette, h), oklab(palette, 1.0 - h));
            for c in 0..3 {
                let (leaving, arriving) = ((after[c] - start[c]) / h, (end[c] - before[c]) / h);
                assert!(
                    (leaving - arriving).abs() < 1e-3,
                    "{}: slope {leaving} against {arriving}",
                    palette.name
                );
            }
            // And the table built from it, sampled across the join, moves by
            // no more there than anywhere else.
            let colours: Vec<_> = (0..=512)
                .map(|i| palette.color(i as f32 / 512.0).to_linear_rgba())
                .collect();
            let step = |a: [f32; 4], b: [f32; 4]| (0..3).map(|c| (a[c] - b[c]).abs()).fold(0.0, f32::max);
            let steepest = colours.windows(2).map(|w| step(w[0], w[1])).fold(0.0, f32::max);
            assert!(step(colours[0], colours[512]) < 1e-6, "{}", palette.name);
            assert!(step(colours[511], colours[1]) <= 2.0 * steepest, "{}", palette.name);
        }
        assert!(cyclic >= 6, "{cyclic} cyclic palettes");
    }

    /// The spline passes through every stop, wherever the stops are.
    #[test]
    fn the_spline_passes_through_its_stops() {
        let stops = [
            (0.0, [0.2, 0.1, -0.1]),
            (0.3, [0.8, -0.05, 0.1]),
            (0.55, [0.5, 0.0, 0.2]),
        ];
        for cyclic in [false, true] {
            let mut knots = stops.to_vec();
            if !cyclic {
                knots.push((1.0, [0.9, 0.0, 0.0]));
            }
            let spline = Spline::new(knots.clone(), cyclic);
            for (at, colour) in knots {
                let got = spline.at(at);
                assert!((0..3).all(|c| (got[c] - colour[c]).abs() < 1e-12), "{at}: {got:?}");
            }
            // Past the ends a ramp holds its end colours; a loop goes round.
            if cyclic {
                let (a, b, c) = (spline.at(1.3), spline.at(-0.7), spline.at(0.3));
                assert!((0..3).all(|k| (a[k] - c[k]).abs() < 1e-12 && (b[k] - c[k]).abs() < 1e-12));
            } else {
                assert_eq!(spline.at(-1.0), spline.at(0.0));
                assert_eq!(spline.at(2.0), spline.at(1.0));
            }
        }
    }

    /// A vivid stop sits on the edge of what sRGB shows: inside it, and only
    /// just. At black and white there is no chroma to have.
    #[test]
    fn the_most_chroma_is_on_the_gamut_edge() {
        for (l, h) in [(0.5, 29.0), (0.72, 140.0), (0.45, 264.0), (0.9, 100.0), (0.3, 330.0)] {
            let c = max_chroma(l, h);
            let at = |c: f64| {
                let (sin, cos) = f64::to_radians(h).sin_cos();
                gamut::in_gamut(gamut::linear_srgb([l, c * cos, c * sin]))
            };
            assert!(c > 0.05 && at(c) && !at(c + 1e-6), "{l} {h}: {c}");
        }
        assert!(max_chroma(0.0, 30.0) < 1e-9 && max_chroma(1.0, 30.0) < 1e-6);
    }

    /// Every stop is a colour sRGB shows, so the palette draws what was
    /// designed rather than what the gamut mapping makes of it; and each
    /// preview runs from the palette's start to its end.
    #[test]
    fn stops_are_in_gamut_and_previews_span_the_palette() {
        for (l, h) in [(0.27, 264.0), (0.79, 68.0), (0.88, 195.0)] {
            let [r, g, b] = gamut::linear_srgb(Stop::Vivid(l, 1.0, h).oklab());
            assert!(gamut::in_gamut([r, g, b]));
        }
        // The cusps of the primaries are the primaries: red at full, the rest
        // off.
        let red = gamut::linear_srgb(Stop::Cusp(29.23).oklab());
        assert!((red[0] - 1.0).abs() < 1e-3 && red[1] < 1e-3 && red[2] < 1e-3, "{red:?}");
        for palette in all() {
            let preview = palette.preview();
            assert_eq!(preview.len(), PREVIEW_SIZE);
            assert_eq!(preview[0], palette.color(0.0).to_rgba8(), "{}", palette.name);
            assert_eq!(
                preview[PREVIEW_SIZE - 1],
                palette.color(1.0).to_rgba8(),
                "{}",
                palette.name
            );
        }
    }
}
