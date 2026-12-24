//! The truth that renders are measured against: every pixel iterated in f64 around a high-precision reference, with
//! rebasing but no BLA or LA table. Corrections are scaled, `δ = 2^k·w`, because f64 underflows at deep zooms.
use dashu::complex::CBig;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PerturbationBasis, ViewBasis, pixel_centre, with_precision};
use rsfractal_mandelbrot::perturbation::{complex_from_f64, norm_sqr_f64, required_precision_bits, to_f64_parts};
use rsfractal_mandelbrot::wide::ldexp;

/// `(|z|², iterations)`, with the whole budget for a point that never escapes.
pub type Escape = (f64, usize);

const GUARD_BITS: usize = 96;

/// From zero up to and including the first value past the bailout.
pub fn orbit(centre: &CBig, max_iterations: usize, bailout: f32) -> Vec<[f64; 2]> {
    let mut z = complex_from_f64(0.0, 0.0, centre.precision());
    let mut values = vec![[0.0, 0.0]];
    for _ in 0..max_iterations {
        z = z.sqr() + centre;
        let value = to_f64_parts(&z);
        values.push(value);
        if norm_sqr_f64(value) > bailout as f64 {
            break;
        }
    }
    values
}

/// One iteration of `δ' = 2·Z·δ + δ² + δc`, for `δ = s·w` and `δc = s·d`. Returns the next `w`.
pub fn step(z: [f64; 2], w: [f64; 2], s: f64, d: [f64; 2]) -> [f64; 2] {
    let sq = [w[0] * w[0] - w[1] * w[1], 2.0 * w[0] * w[1]];
    [
        2.0 * (z[0] * w[0] - z[1] * w[1]) + s * sq[0] + d[0],
        2.0 * (z[0] * w[1] + z[1] * w[0]) + s * sq[1] + d[1],
    ]
}

pub struct Landed {
    /// Index into the reference orbit.
    pub m: usize,
    /// `δ = 2^k·w`.
    pub w: [f64; 2],
    pub k: i32,
    pub z: [f64; 2],
    /// `z / 2^k`, which stays accurate where `z` underflows f64.
    pub scaled: [f64; 2],
}

/// Iterates the point `δc = 2^k·d` from the reference. `each` sees every iteration, the escaping one too.
pub fn perturbed(
    orbit: &[[f64; 2]],
    mut d: [f64; 2],
    mut k: i32,
    max_iterations: usize,
    bailout: f64,
    mut each: impl FnMut(&Landed),
) -> Escape {
    let mut s = ldexp(1.0, k);
    let mut w = [0.0, 0.0];
    let mut m = 0;
    for n in 1..=max_iterations {
        w = step(orbit[m], w, s, d);
        m += 1;
        let z = orbit[m];
        let landed = Landed {
            m,
            w,
            k,
            z: [z[0] + s * w[0], z[1] + s * w[1]],
            scaled: [z[0] / s + w[0], z[1] / s + w[1]],
        };
        each(&landed);
        let norm = norm_sqr_f64(landed.z);
        if norm > bailout {
            return (norm, n);
        }
        if m + 1 >= orbit.len() || norm_sqr_f64(landed.scaled) < norm_sqr_f64(w) {
            w = landed.scaled;
            m = 0;
        }
        let size = norm_sqr_f64(w);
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

pub struct Truth<'a> {
    view: &'a Mandelbrot,
    centre: CBig,
    pub orbit: Vec<[f64; 2]>,
    k: i32,
    perturbation: PerturbationBasis,
    direct: ViewBasis,
}

impl<'a> Truth<'a> {
    /// `view`'s reference must be up to date, for [`Self::as_rendered`].
    pub fn new(view: &'a Mandelbrot) -> Self {
        let bits = required_precision_bits(view.zoom.x) + GUARD_BITS;
        let centre = with_precision(view.centre(), bits);
        Self {
            view,
            orbit: orbit(&centre, view.max_iterations, view.bailout),
            centre,
            k: view.zoom.x.max(view.zoom.y).log2().floor() as i32,
            perturbation: view.perturbation_basis(),
            direct: view.view_basis(),
        }
    }

    /// `δc` at the pixel's exact centre.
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

    /// `δc` at the renderers' f32 position. Where this changes the result, f32 can't settle the pixel.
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

    pub fn perturbed(&self, dc: [f64; 2], each: impl FnMut(&Landed)) -> Escape {
        let s = ldexp(1.0, self.k);
        perturbed(
            &self.orbit,
            dc.map(|v| v / s),
            self.k,
            self.view.max_iterations,
            self.view.bailout as f64,
            each,
        )
    }

    /// Iterates the same point from scratch in high precision.
    pub fn direct_hp(&self, dc: [f64; 2], mut each: impl FnMut(&Landed)) -> Escape {
        let c = &self.centre + complex_from_f64(dc[0], dc[1], self.centre.precision());
        let mut value = complex_from_f64(0.0, 0.0, c.precision());
        for n in 1..=self.view.max_iterations {
            value = value.sqr() + &c;
            let z = to_f64_parts(&value);
            each(&Landed {
                m: n,
                w: z,
                k: 0,
                z,
                scaled: z,
            });
            let norm = norm_sqr_f64(z);
            if norm > self.view.bailout as f64 {
                return (norm, n);
            }
        }
        (0.0, self.view.max_iterations)
    }

    pub fn escapes(&self, at: fn(&Self, usize) -> [f64; 2]) -> Vec<Escape> {
        (0..self.view.width * self.view.height)
            .into_par_iter()
            .map(|index| self.perturbed(at(self, index), |_| ()))
            .collect()
    }

    /// `count` pseudorandom pixels, the same every run.
    pub fn scatter(&self, count: usize) -> Vec<usize> {
        (0..count as u64)
            .map(|i| i.wrapping_mul(0x9E37_79B9_7F4A_7C15) as usize % (self.view.width * self.view.height))
            .collect()
    }

    pub fn verify(&self, count: usize) -> Vec<(usize, Escape)> {
        self.scatter(count)
            .into_par_iter()
            .map(|index| (index, self.direct_hp(self.exact(index), |_| ())))
            .collect()
    }
}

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

#[derive(Default)]
pub struct Errors {
    pixels: usize,
    inside_out: usize,
    count: usize,
    /// Smoothed counts more than 0.1 apart: the colour bands visibly shift.
    band: usize,
    /// More than 1e-3 apart.
    any: usize,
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
