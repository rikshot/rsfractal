use clap::Parser;
use rsfractal_mandelbrot::gamut::{self, JND};
use rsfractal_mandelbrot::mandelbrot::{COLORING_LUT_SIZE, Coloring, Mandelbrot, linear_to_srgb};
use rsfractal_tools::png;
use rsfractal_tools::rng::Rng;
use rsfractal_tools::timing::{median_of, time};

/// The palette table against sRGB.
///
/// For each colouring's ramp (`Mandelbrot::ramp_color`), how many of the
/// table's entries lie outside sRGB, and for those, how far each way of
/// bringing them in moves them from the colour asked for: clipping each
/// channel, as the table used to, and the CSS Color 4 gamut mapping it uses
/// now (`Mandelbrot::palette_color`). Measured in Oklch, as hue turned (in
/// degrees, among entries that keep a visible chroma) and lightness moved
/// (in just-noticeable differences, 0.02), and as ΔEOK between the two.
///
/// Then the table's resolution: the largest error, in sRGB code values, of
/// interpolating the table rather than evaluating the ramp, over a million
/// positions. A cyclic mapping runs the same table there and back, so this
/// covers it too.
///
/// Given two renders of one view, also how many pixels moved between them
/// and by how much, in ΔEOK.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Two renders of one view, as PNGs, to compare.
    #[arg(requires = "after")]
    before: Option<String>,
    after: Option<String>,
}

fn decode(v: f32) -> f64 {
    let v = v as f64;
    if v <= 0.04045 {
        v / 12.92
    } else {
        ((v + 0.055) / 1.055).powf(2.4)
    }
}

/// Linear sRGB of a gamma-encoded colour, unclipped.
fn linear(rgb: [f32; 3]) -> [f64; 3] {
    rgb.map(|v| v.signum() as f64 * decode(v.abs()))
}

fn oklch(linear: [f64; 3]) -> [f64; 3] {
    let [l, a, b] = gamut::oklab(linear);
    [l, a.hypot(b), b.atan2(a).to_degrees()]
}

fn turn(x: f64, y: f64) -> f64 {
    ((x - y + 540.0).rem_euclid(360.0) - 180.0).abs()
}

#[derive(Default)]
struct Error {
    hue: (f64, f64, usize),
    lightness: (f64, f64),
}

impl Error {
    fn add(&mut self, want: [f64; 3], got: [f64; 3]) {
        let (w, g) = (oklch(want), oklch(got));
        // Below this chroma the hue does not show, and is noise.
        if g[1] > 0.03 {
            let hue = turn(w[2], g[2]);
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
    let args = Args::parse();
    let mut m = Mandelbrot::default();
    let last = (COLORING_LUT_SIZE - 1) as f32;
    let mut ramps = vec![(Coloring::LCH, 0, "LCH".to_string())];
    for (i, palette) in m.palettes().iter().enumerate() {
        ramps.push((Coloring::Palette, i, format!("Palette {}", palette.name)));
    }
    for (coloring, palette, name) in ramps {
        m.coloring = coloring;
        m.selected_palette = palette;
        let (mut outside, mut clipped, mut mapped, mut apart, mut worst_apart) =
            (0, Error::default(), Error::default(), 0.0, 0.0f64);
        for i in 0..COLORING_LUT_SIZE {
            let t = i as f32 / last;
            let c = m.ramp_color(t);
            let want = linear([c.r, c.g, c.b]);
            if [c.r, c.g, c.b].iter().all(|v| (0.0..=1.0).contains(v)) {
                continue;
            }
            outside += 1;
            let clip = want.map(|v| v.clamp(0.0, 1.0));
            let c = m.palette_color(t);
            let map = linear([c.r, c.g, c.b]);
            clipped.add(want, clip);
            mapped.add(want, map);
            let d = gamut::delta_eok(clip, map);
            apart += d;
            worst_apart = worst_apart.max(d);
        }
        println!(
            "{name}: {outside} of {COLORING_LUT_SIZE} entries ({:.1}%) outside sRGB",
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

        // What the mapping costs a table, built on one thread: the ramp alone
        // against the ramp mapped into the gamut.
        let table = |f: &dyn Fn(f32) -> [f32; 4]| {
            median_of(21, || {
                time(|| {
                    for i in 0..COLORING_LUT_SIZE {
                        std::hint::black_box(f(i as f32 / last));
                    }
                })
                .0
            })
        };
        println!(
            "  a table on one thread: {:.3} ms as the ramp, {:.3} ms mapped into the gamut",
            table(&|t| m.ramp_color(t).clamp().to_linear_rgba()),
            table(&|t| m.palette_color(t).clamp().to_linear_rgba())
        );

        // The table interpolated against the ramp evaluated, both encoded.
        let lut = m.build_smooth_lut();
        let (mut worst, mut off) = (0u8, 0usize);
        let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
        const SAMPLES: usize = 1_000_000;
        for _ in 0..SAMPLES {
            let t = (rng.bits() >> 40) as f32 / (1u64 << 24) as f32;
            let table = Mandelbrot::sample_lut(&lut, t);
            let [r, g, b, _] = m.palette_color(t).to_linear_rgba();
            let exact = [r, g, b].map(linear_to_srgb);
            let error = (0..3).map(|c| table[c].abs_diff(exact[c])).max().unwrap();
            worst = worst.max(error);
            off += (error > 1) as usize;
        }
        println!(
            "  table of {COLORING_LUT_SIZE} against the ramp: worst {worst} code values, {:.3}% of positions off by more than one",
            100.0 * off as f64 / SAMPLES as f64
        );
    }

    if let (Some(before), Some(after)) = (&args.before, &args.after) {
        let (a, b) = png::open_pair(before, after);
        let px = |p: &image::Rgba<u8>| linear([p[0], p[1], p[2]].map(|v| v as f32 / 255.0));
        let (mut changed, mut noticeable, mut sum, mut worst) = (0, 0, 0.0, 0.0f64);
        for (p, q) in a.pixels().zip(b.pixels()) {
            if p != q {
                let d = gamut::delta_eok(px(p), px(q));
                changed += 1;
                noticeable += (d >= JND) as usize;
                sum += d;
                worst = worst.max(d);
            }
        }
        let n = (a.width() * a.height()) as f64;
        println!(
            "{after} against {before}: {:.2}% of pixels changed, {:.2}% by a noticeable difference or more; ΔEOK {:.4} mean among the changed, {:.4} worst",
            100.0 * changed as f64 / n,
            100.0 * noticeable as f64 / n,
            sum / changed.max(1) as f64,
            worst
        );
    }
}
