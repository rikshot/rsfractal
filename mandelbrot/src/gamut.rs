//! Brings colours into the sRGB gamut by lowering their Oklch chroma, which keeps
//! hue and lightness, as CSS Color 4 does:
//! <https://www.w3.org/TR/css-color-4/#css-gamut-mapping>

use std::f64::consts::{PI, TAU};

use colorgrad::Color;

/// One just-noticeable difference in Oklab, from CSS Color 4.
pub const JND: f64 = 0.02;

/// Precision of the chroma search.
const EPSILON: f64 = 0.0001;

/// Returns a colour already in gamut unchanged, to the bit.
pub(crate) fn into_srgb(color: Color) -> Color {
    if [color.r, color.g, color.b].iter().all(|v| (0.0..=1.0).contains(v)) {
        return color;
    }
    let [r, g, b, alpha] = color.to_linear_rgba();
    let [r, g, b] = map([r, g, b].map(f64::from)).map(|v| v as f32);
    Color::from_linear_rgba(r, g, b, alpha)
}

/// CSS Color 4's algorithm, step for step, on linear sRGB.
fn map(linear: [f64; 3]) -> [f64; 3] {
    if in_gamut(linear) {
        return linear;
    }
    let [lightness, a, b] = oklab(linear);
    if lightness >= 1.0 {
        return [1.0; 3];
    }
    if lightness <= 0.0 {
        return [0.0; 3];
    }
    let mut clipped = clip(linear);
    if delta_eok(clipped, linear) < JND {
        return clipped;
    }
    let (sin, cos) = b.atan2(a).sin_cos();
    let (mut min, mut max) = (0.0, a.hypot(b));
    let mut min_in_gamut = true;
    while max - min > EPSILON {
        let chroma = 0.5 * (min + max);
        let current = linear_srgb([lightness, chroma * cos, chroma * sin]);
        if min_in_gamut && in_gamut(current) {
            min = chroma;
            continue;
        }
        clipped = clip(current);
        let error = delta_eok(clipped, current);
        if error < JND {
            if JND - error < EPSILON {
                return clipped;
            }
            min_in_gamut = false;
            min = chroma;
        } else {
            max = chroma;
        }
    }
    clipped
}

pub(crate) fn in_gamut(linear: [f64; 3]) -> bool {
    linear.iter().all(|v| (0.0..=1.0).contains(v))
}

fn clip(linear: [f64; 3]) -> [f64; 3] {
    linear.map(|v| v.clamp(0.0, 1.0))
}

/// CSS Color 4's deltaEOK, on linear sRGB.
pub fn delta_eok(x: [f64; 3], y: [f64; 3]) -> f64 {
    let (x, y) = (oklab(x), oklab(y));
    ((x[0] - y[0]).powi(2) + (x[1] - y[1]).powi(2) + (x[2] - y[2]).powi(2)).sqrt()
}

/// Oklab from linear sRGB, with Ottosson's matrices. Also works for colours outside
/// the gamut.
pub(crate) fn oklab([r, g, b]: [f64; 3]) -> [f64; 3] {
    let l = (0.412_221_470_8 * r + 0.536_332_536_3 * g + 0.051_445_992_9 * b).cbrt();
    let m = (0.211_903_498_2 * r + 0.680_699_545_1 * g + 0.107_396_956_6 * b).cbrt();
    let s = (0.088_302_461_9 * r + 0.281_718_837_6 * g + 0.629_978_700_5 * b).cbrt();
    [
        0.210_454_255_3 * l + 0.793_617_785 * m - 0.004_072_046_8 * s,
        1.977_998_495_1 * l - 2.428_592_205 * m + 0.450_593_709_9 * s,
        0.025_904_037_1 * l + 0.782_771_766_2 * m - 0.808_675_766 * s,
    ]
}

/// Lightness, chroma, and hue in radians, from linear sRGB.
pub fn oklch(linear: [f64; 3]) -> [f64; 3] {
    let [l, a, b] = oklab(linear);
    [l, a.hypot(b), b.atan2(a)]
}

/// `x - y` in radians, wrapped to `[-π, π)`.
pub fn hue_turn(x: f64, y: f64) -> f64 {
    (x - y + PI).rem_euclid(TAU) - PI
}

/// The inverse of [`oklab`].
pub(crate) fn linear_srgb([lightness, a, b]: [f64; 3]) -> [f64; 3] {
    let l = (lightness + 0.396_337_777_4 * a + 0.215_803_757_3 * b).powi(3);
    let m = (lightness - 0.105_561_345_8 * a - 0.063_854_172_8 * b).powi(3);
    let s = (lightness - 0.089_484_177_5 * a - 1.291_485_548 * b).powi(3);
    [
        4.076_741_662_1 * l - 3.307_711_591_3 * m + 0.230_969_929_2 * s,
        -1.268_438_004_6 * l + 2.609_757_401_1 * m - 0.341_319_396_5 * s,
        -0.004_196_086_3 * l - 0.703_418_614_7 * m + 1.707_614_701 * s,
    ]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn oklab_round_trips_and_has_white_at_one() {
        for c in [[0.2, 0.5, 0.9], [1.0, 0.0, 0.0], [-0.1, 0.4, 1.2], [0.0, 0.0, 0.0]] {
            let back = linear_srgb(oklab(c));
            assert!(c.iter().zip(back).all(|(x, y)| (x - y).abs() < 1e-6), "{c:?}: {back:?}");
        }
        let [l, a, b] = oklab([1.0; 3]);
        assert!((l - 1.0).abs() < 1e-6 && a.abs() < 1e-6 && b.abs() < 1e-6);
    }

    #[test]
    fn a_colour_in_gamut_is_untouched() {
        for c in [[0.0, 0.0, 0.0], [1.0, 1.0, 1.0], [0.3, 0.7, 0.01]] {
            assert_eq!(map(c), c);
        }
        let color = Color::new(0.25, 0.5, 0.75, 1.0);
        let kept = into_srgb(color);
        assert_eq!([kept.r, kept.g, kept.b, kept.a], [color.r, color.g, color.b, color.a]);
    }

    #[test]
    fn a_colour_outside_is_brought_in_at_its_hue_and_lightness() {
        let mut worst_clipped_hue: f64 = 0.0;
        for i in 0..360 {
            let h = (i as f64).to_radians();
            for (l, c) in [(0.45, 0.25), (0.6, 0.3), (0.8, 0.2), (0.95, 0.1)] {
                let origin = linear_srgb([l, c * h.cos(), c * h.sin()]);
                if in_gamut(origin) {
                    continue;
                }
                let mapped = map(origin);
                assert!(in_gamut(mapped), "{origin:?}");
                // Distance from the nearest colour of the origin's lightness and hue.
                let ([l0, _, h0], [l1, c1, h1]) = (oklch(origin), oklch(mapped));
                let off_hue = c1 * hue_turn(h1, h0).sin();
                assert!((l1 - l0).hypot(off_hue) < JND, "{l0}, {h0} → {l1}, {h1} at chroma {c1}");
                worst_clipped_hue = worst_clipped_hue.max(hue_turn(oklch(clip(origin))[2], h0).abs());
            }
        }
        assert!(worst_clipped_hue > 0.3, "clipping turns hue by {worst_clipped_hue} rad");
    }

    #[test]
    fn the_ends_and_the_near_misses() {
        assert_eq!(map(linear_srgb([1.2, 0.1, 0.0])), [1.0; 3]);
        assert_eq!(map(linear_srgb([-0.1, 0.1, 0.0])), [0.0; 3]);
        let near = [1.001, 0.5, 0.2];
        assert_eq!(map(near), clip(near));
        let mapped = into_srgb(Color::from_linear_rgba(1.5, 0.2, -0.3, 0.5));
        assert!([mapped.r, mapped.g, mapped.b].iter().all(|v| (0.0..=1.0).contains(v)));
        assert_eq!(mapped.a, 0.5);
    }
}
