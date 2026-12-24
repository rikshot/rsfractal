use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::gamut::{self, JND};
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, Coloring, Mandelbrot, linear_to_srgb};
use rsfractal_tools::colour::colourings;
use rsfractal_tools::timing::median_time;

/// Measures how much of each palette lies outside sRGB, how far clipping and CSS
/// gamut mapping (which the renderers use) move those colours, what the mapping
/// costs, and the error of interpolating the palette table.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args;

fn widened([r, g, b, _]: [f32; 4]) -> [f64; 3] {
    [r, g, b].map(f64::from)
}

#[derive(Default)]
struct Error {
    hue: (f64, f64, usize),
    lightness: (f64, f64),
}

impl Error {
    fn add(&mut self, want: [f64; 3], got: [f64; 3]) {
        let (w, g) = (gamut::oklch(want), gamut::oklch(got));
        // Below this chroma the hue is invisible noise.
        if g[1] > 0.03 {
            let hue = gamut::hue_turn(w[2], g[2]).abs().to_degrees();
            self.hue = (self.hue.0 + hue, self.hue.1.max(hue), self.hue.2 + 1);
        }
        let lightness = (w[0] - g[0]).abs() / JND;
        self.lightness = (self.lightness.0 + lightness, self.lightness.1.max(lightness));
    }

    fn line(&self, n: usize) -> String {
        format!(
            "hue turned {:.2}° mean, {:.2}° worst; lightness moved {:.2} JND mean, {:.2} worst",
            self.hue.0 / self.hue.2.max(1) as f64,
            self.hue.1,
            self.lightness.0 / n.max(1) as f64,
            self.lightness.1
        )
    }
}

fn main() {
    Args::parse();
    let last = (COLORING_LUT_SIZE - 1) as f32;
    for (name, m) in colourings(&Mandelbrot::default()) {
        let kind = if m.coloring == Coloring::Palette {
            "Palette "
        } else {
            ""
        };
        let (mut outside, mut clipped, mut mapped, mut apart, mut worst_apart) =
            (0, Error::default(), Error::default(), 0.0, 0.0f64);
        for i in 0..COLORING_LUT_SIZE {
            let t = i as f32 / last;
            let c = m.ramp_color(t);
            let want = widened(c.to_linear_rgba());
            if [c.r, c.g, c.b].iter().all(|v| (0.0..=1.0).contains(v)) {
                continue;
            }
            outside += 1;
            let clip = want.map(|v| v.clamp(0.0, 1.0));
            let map = widened(m.palette_color(t).to_linear_rgba());
            clipped.add(want, clip);
            mapped.add(want, map);
            let d = gamut::delta_eok(clip, map);
            apart += d;
            worst_apart = worst_apart.max(d);
        }
        println!(
            "{kind}{name}: {outside} of {COLORING_LUT_SIZE} entries ({:.1}%) outside sRGB",
            100.0 * outside as f64 / COLORING_LUT_SIZE as f64
        );
        if outside > 0 {
            println!("  clipped per channel: {}", clipped.line(outside));
            println!("  CSS gamut-mapped:    {}", mapped.line(outside));
            println!(
                "  the two apart by ΔEOK {:.4} mean, {:.4} worst ({:.2} JND)",
                apart / outside as f64,
                worst_apart,
                worst_apart / JND
            );
        }

        let table = |f: &dyn Fn(f32) -> [f32; 4]| {
            median_time(21, || {
                for i in 0..COLORING_LUT_SIZE {
                    std::hint::black_box(f(i as f32 / last));
                }
            })
        };
        println!(
            "  a table on one thread: {:.3} ms as the ramp, {:.3} ms mapped into the gamut",
            table(&|t| m.ramp_color(t).clamp().to_linear_rgba()),
            table(&|t| m.palette_color(t).clamp().to_linear_rgba())
        );

        let lut = m.build_smooth_lut();
        const SAMPLES: usize = 1_000_000;
        let (worst, off) = (0..SAMPLES)
            .into_par_iter()
            .map(|i| {
                let t = i as f32 / SAMPLES as f32;
                let table = Mandelbrot::sample_lut(&lut, t);
                let exact = m.palette_color(t).to_linear_rgba().map(linear_to_srgb);
                let error = (0..3).map(|c| table[c].abs_diff(exact[c])).max().unwrap();
                (error, (error > 1) as usize)
            })
            .reduce(|| (0u8, 0), |a, b| (a.0.max(b.0), a.1 + b.1));
        println!(
            "  table of {COLORING_LUT_SIZE} against the ramp: worst {worst} code values, {:.3}% of positions off by more than one",
            100.0 * off as f64 / SAMPLES as f64
        );
    }
}
