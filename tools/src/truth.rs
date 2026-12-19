//! The truth a render is measured against: every pixel iterated in f64, 29
//! bits more than the renderers' f32, by perturbation around a reference
//! computed `GUARD_BITS` past the zoom's precision and kept in f64, rebasing
//! as the renderers do but with no table, so that nothing stands between a
//! pixel and its exact orbit but f64's rounding. The correction is carried
//! scaled, `δ = 2^k·w`, so that f64's exponents reach the deepest zoom there
//! is. [`Truth::direct_hp`] checks it, iterating a pixel's own `c` from scratch
//! in high precision.
use dashu::complex::CBig;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PerturbationBasis, ViewBasis, pixel_centre, with_precision};
use rsfractal_mandelbrot::perturbation::{complex_from_f64, required_precision_bits, to_f64_parts};

/// `(|z|², iterations)` of a point, as [`Mandelbrot::escape_data`] has it: one
/// that never escapes has the whole budget for its count.
pub type Escape = (f64, usize);

/// The precision of the reference beyond what the zoom asks for.
const GUARD_BITS: usize = 96;

/// `v·2^e`, for an `e` in f64's normal range: past it zero, or as far as f64
/// reaches.
pub fn ldexp(v: f64, e: i32) -> f64 {
    v * 2f64.powi(e.clamp(-1074, 1023))
}

fn norm_sq(z: [f64; 2]) -> f64 {
    z[0] * z[0] + z[1] * z[1]
}

/// Where one iteration landed, before any rebase.
pub struct Landed {
    /// The index of its reference value.
    pub m: usize,
    /// The correction to that, `δ = 2^k·w`.
    pub w: [f64; 2],
    pub k: i32,
    pub z: [f64; 2],
    /// `z / 2^k`, which keeps its digits where `z` is below f64's range.
    pub scaled: [f64; 2],
}

/// The point `δc = 2^k·d` from the reference whose values `orbit` holds, by
/// scaled perturbation with rebasing and no approximation. Each iteration is
/// shown to `step`, the one that escapes among them.
pub fn perturbed(
    orbit: &[[f64; 2]],
    mut d: [f64; 2],
    mut k: i32,
    max_iterations: usize,
    bailout: f64,
    mut step: impl FnMut(&Landed),
) -> Escape {
    let mut s = ldexp(1.0, k);
    let mut w = [0.0, 0.0];
    let mut m = 0;
    for n in 1..=max_iterations {
        let z = orbit[m];
        let sq = [w[0] * w[0] - w[1] * w[1], 2.0 * w[0] * w[1]];
        w = [
            2.0 * (z[0] * w[0] - z[1] * w[1]) + s * sq[0] + d[0],
            2.0 * (z[0] * w[1] + z[1] * w[0]) + s * sq[1] + d[1],
        ];
        m += 1;
        let z = orbit[m];
        let landed = Landed {
            m,
            w,
            k,
            z: [z[0] + s * w[0], z[1] + s * w[1]],
            scaled: [z[0] / s + w[0], z[1] / s + w[1]],
        };
        step(&landed);
        let norm = norm_sq(landed.z);
        if norm > bailout {
            return (norm, n);
        }
        if m + 1 >= orbit.len() || norm_sq(landed.scaled) < norm_sq(w) {
            w = landed.scaled;
            m = 0;
        }
        let size = norm_sq(w);
        if size > 1e100 || (size < 1e-100 && size > 0.0) {
            let shift = (size.log2() * 0.5).round() as i32;
            w = w.map(|v| ldexp(v, -shift));
            d = d.map(|v| ldexp(v, -shift));
            k += shift;
            s = ldexp(1.0, k);
        }
    }
    (0.0, max_iterations)
}

/// A view's truth: its centre in high precision, and the orbit of that as f64.
pub struct Truth<'a> {
    view: &'a Mandelbrot,
    centre: CBig,
    /// Up to the first value past the bailout, that one included.
    pub orbit: Vec<[f64; 2]>,
    k: i32,
    perturbation: PerturbationBasis,
    direct: ViewBasis,
}

impl<'a> Truth<'a> {
    /// `view` has to be up to date, for where [`Self::as_rendered`] puts its
    /// pixels.
    pub fn new(view: &'a Mandelbrot) -> Self {
        let bits = required_precision_bits(view.zoom.x) + GUARD_BITS;
        let centre = match &view.high_precision_position {
            Some(centre) => with_precision(centre.clone(), bits),
            None => complex_from_f64(view.position.x as f64, view.position.y as f64, bits),
        };
        let mut z = complex_from_f64(0.0, 0.0, bits);
        let mut orbit = vec![[0.0, 0.0]];
        for _ in 0..view.max_iterations {
            z = z.sqr() + &centre;
            let value = to_f64_parts(&z);
            orbit.push(value);
            if norm_sq(value) > view.bailout as f64 {
                break;
            }
        }
        let (width, height) = (view.width as f64, view.height as f64);
        Self {
            view,
            centre,
            orbit,
            k: view.zoom.x.max(view.zoom.y).log2().floor() as i32,
            perturbation: view.perturbation_basis(width, height),
            direct: view.view_basis(width, height),
        }
    }

    /// `δc` at the exact centre of pixel `index`.
    pub fn exact(&self, index: usize) -> [f64; 2] {
        let Mandelbrot {
            width, height, zoom, ..
        } = self.view;
        let (x, y) = pixel_centre(index, *width);
        let (u, v) = (
            (x as f64 / *width as f64 * 2.0 - 1.0) * zoom.x,
            (y as f64 / *height as f64 * 2.0 - 1.0) * zoom.y,
        );
        let (sin, cos) = self.view.rotation.sin_cos();
        [cos * u - sin * v, sin * u + cos * v]
    }

    /// `δc` where the renderers put pixel `index`, by their f32 basis. What
    /// moves between this and [`Self::exact`] is beyond f32 to settle.
    pub fn as_rendered(&self, index: usize) -> [f64; 2] {
        let (x, y) = pixel_centre(index, self.view.width);
        if self.view.perturbation_active() {
            let d = self.perturbation.at(x, y);
            let s = ldexp(1.0, self.perturbation.scale_exponent);
            let (re, im) = self.view.reference_offset();
            [d[0] as f64 * s + re, d[1] as f64 * s + im]
        } else {
            let c = self.direct.at(x, y);
            let [re, im] = to_f64_parts(&self.centre);
            [c.re as f64 - re, c.im as f64 - im]
        }
    }

    /// The point `dc` from the centre, each iteration shown to `step`.
    pub fn perturbed(&self, dc: [f64; 2], step: impl FnMut(&Landed)) -> Escape {
        let s = ldexp(1.0, self.k);
        perturbed(
            &self.orbit,
            dc.map(|v| v / s),
            self.k,
            self.view.max_iterations,
            self.view.bailout as f64,
            step,
        )
    }

    /// The same point iterated from scratch in high precision, unscaled.
    pub fn direct_hp(&self, dc: [f64; 2], mut step: impl FnMut(&Landed)) -> Escape {
        let c = &self.centre + complex_from_f64(dc[0], dc[1], self.centre.precision());
        let mut value = complex_from_f64(0.0, 0.0, c.precision());
        for n in 1..=self.view.max_iterations {
            value = value.sqr() + &c;
            let z = to_f64_parts(&value);
            step(&Landed {
                m: n,
                w: z,
                k: 0,
                z,
                scaled: z,
            });
            if norm_sq(z) > self.view.bailout as f64 {
                return (norm_sq(z), n);
            }
        }
        (0.0, self.view.max_iterations)
    }

    /// Every pixel of the frame, where `at` puts it.
    pub fn escapes(&self, at: fn(&Self, usize) -> [f64; 2]) -> Vec<Escape> {
        (0..self.view.width * self.view.height)
            .into_par_iter()
            .map(|index| self.perturbed(at(self, index), |_| ()))
            .collect()
    }

    /// `count` pixels scattered over the frame, the same every run.
    pub fn scatter(&self, count: usize) -> Vec<usize> {
        (0..count as u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize % (self.view.width * self.view.height))
            .collect()
    }
}

/// The CPU renderer's own escapes.
pub fn rendered(view: &Mandelbrot) -> Vec<Escape> {
    view.escape_data()
        .into_iter()
        .map(|(norm, n)| (norm as f64, n))
        .collect()
}

/// The renderers' smoothed count, in f64.
pub fn smooth((norm_sq, iterations): Escape) -> f64 {
    let zn = norm_sq.ln() / 2.0;
    ((iterations + 1) as f64 - (zn / std::f64::consts::LN_2).ln() / std::f64::consts::LN_2).max(0.0)
}

/// How far one set of escapes strays from another.
#[derive(Default)]
pub struct Errors {
    pixels: usize,
    /// Pixels inside in one and escaped in the other.
    inside_out: usize,
    /// Escaped in both, at different iteration counts.
    count: usize,
    /// Escaped in both, smoothed counts more than 0.1 apart: a visible shift
    /// of the colour bands.
    band: usize,
    /// Escaped in both, smoothed counts more than 1e-3 apart.
    any: usize,
    /// The farthest apart two smoothed counts are.
    pub worst: f64,
}

impl Errors {
    pub fn of(a: &[Escape], b: &[Escape], max_iterations: usize) -> Self {
        let mut errors = Self {
            pixels: a.len(),
            ..Self::default()
        };
        for (&p, &q) in a.iter().zip(b) {
            let (inside_p, inside_q) = (p.1 >= max_iterations, q.1 >= max_iterations);
            if inside_p != inside_q {
                errors.inside_out += 1;
            } else if !inside_p {
                errors.count += (p.1 != q.1) as usize;
                let error = (smooth(p) - smooth(q)).abs();
                errors.band += (error > 0.1) as usize;
                errors.any += (error > 1e-3) as usize;
                errors.worst = errors.worst.max(error);
            }
        }
        errors
    }
}

impl std::fmt::Display for Errors {
    fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        let pct = |n: usize| 100.0 * n as f64 / self.pixels as f64;
        write!(
            f,
            "inside/out {:6.3}%  count {:6.3}%  band>0.1 {:6.3}%  >1e-3 {:6.3}%",
            pct(self.inside_out),
            pct(self.count),
            pct(self.band),
            pct(self.any)
        )
    }
}
