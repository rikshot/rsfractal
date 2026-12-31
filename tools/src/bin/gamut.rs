use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::gamut::{self, JND};
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, Coloring, Mandelbrot};
use rsfractal_mandelbrot::srgb::linear_to_srgb;
use rsfractal_tools::colour::colourings;
use rsfractal_tools::timing::percent;

/// Measures how much of each palette lies outside sRGB, how far the gamut mapping
/// moves those colours, and the error of interpolating the palette table.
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
        let (mut outside, mut mapped) = (0, Error::default());
        for i in 0..COLORING_LUT_SIZE {
            let t = i as f32 / last;
            let c = m.ramp_color(t);
            if [c.r, c.g, c.b].iter().all(|v| (0.0..=1.0).contains(v)) {
                continue;
            }
            outside += 1;
            let [want, got] = [c, m.palette_color(t)].map(|colour| widened(colour.to_linear_rgba()));
            mapped.add(want, got);
        }
        println!(
            "{kind}{name}: {outside} of {COLORING_LUT_SIZE} entries ({:.1}%) outside sRGB",
            percent(outside, COLORING_LUT_SIZE)
        );
        if outside > 0 {
            println!("  mapped: {}", mapped.line(outside));
        }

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
            percent(off, SAMPLES)
        );
    }
}
