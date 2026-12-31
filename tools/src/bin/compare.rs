use clap::Parser;
use rsfractal_mandelbrot::gamut::{self, JND};
use rsfractal_mandelbrot::mandelbrot::INSIDE;
use rsfractal_tools::colour::linear;
use rsfractal_tools::png::{self, Difference};
use rsfractal_tools::timing::percent;

/// Compares renders (PNGs) with a reference: the share of pixels that differ at
/// all, and by more than 16/255 in some channel.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Also print pixel counts, and the mean channel error (alpha included).
    #[arg(long)]
    counts: bool,
    /// Also print a histogram of worst channel differences. Small ones
    /// everywhere mean rounding; a few large ones, different escape counts.
    #[arg(long, verbatim_doc_comment)]
    histogram: bool,
    /// Also print how visible the differences are, as ΔEOK.
    #[arg(long)]
    delta_e: bool,
    reference: String,
    #[arg(required = true, value_name = "IMAGE")]
    images: Vec<String>,
}

fn main() {
    let args = Args::parse();
    let reference = png::open(&args.reference);
    let pixels = reference.width() as usize * reference.height() as usize;
    let share = |n: usize| percent(n, pixels);
    for path in &args.images {
        let image = png::open(path);
        assert_eq!(
            reference.dimensions(),
            image.dimensions(),
            "{} and {path} differ in size",
            args.reference
        );
        let difference = Difference::of(&reference, &image);
        let (any, big) = (difference.past(0), difference.past(16));
        if args.images.len() > 1 {
            print!("{path}: ");
        }
        println!("{:6.2}% differ, {:6.2}% by >16/255", share(any), share(big));

        let pairs = || reference.pixels().zip(image.pixels()).map(|(p, q)| (p.0, q.0));
        if args.counts {
            println!(
                "  {} exact ({:.3}%), {big} off by >16 ({:.3}%), mean channel error {:.4}",
                pixels - any,
                share(pixels - any),
                share(big),
                difference.sum as f64 / (4 * pixels) as f64,
            );
        }
        if args.histogram {
            let mut rest = pixels;
            let row = [
                ("0", 0),
                ("1", 1),
                ("2", 2),
                ("3-4", 4),
                ("5-8", 8),
                ("9-16", 16),
                ("17-32", 32),
                ("33-64", 64),
                (">64", 255),
            ]
            .map(|(label, to)| {
                let past = difference.past(to);
                let count = std::mem::replace(&mut rest, past) - past;
                format!("{label}:{:.2}%", share(count))
            });
            let black = pairs().filter(|&(p, q)| (p == INSIDE) != (q == INSIDE)).count();
            println!("  {}  black in one only:{:.2}%", row.join(" "), share(black));
        }
        if args.delta_e {
            let (mut noticeable, mut sum, mut worst) = (0, 0.0, 0.0f64);
            for (p, q) in pairs().filter(|(p, q)| p != q) {
                let d = gamut::delta_eok(linear(p), linear(q));
                noticeable += (d >= JND) as usize;
                sum += d;
                worst = worst.max(d);
            }
            println!(
                "  {:.2}% off by a noticeable difference or more; ΔEOK {:.4} mean among those that differ, {worst:.4} worst",
                share(noticeable),
                sum / any.max(1) as f64,
            );
        }
    }
}
