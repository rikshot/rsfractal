use clap::Parser;
use rsfractal_tools::png;

/// How far two renders of one view, as PNGs, differ, pixel by pixel: a histogram
/// of each pixel's worst channel difference.
///
/// `compare` gives the two totals; this separates rounding (a difference of one
/// or two code values everywhere, the sign of a colouring or encoding mismatch)
/// from escape-count differences (a few pixels far off), and counts the pixels
/// that are black in one image only, which is an interior decision rather than a
/// colour.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    a: String,
    b: String,
}

fn main() {
    let args = Args::parse();
    let (a, b) = png::open_pair(&args.a, &args.b);
    let n = (a.width() * a.height()) as f64;
    let bounds = [0u8, 1, 2, 4, 8, 16, 32, 64, 255];
    let mut counts = [0usize; 9];
    let mut black = 0;
    let is_black = |p: &image::Rgba<u8>| p.0 == [0, 0, 0, 0xFF];
    for (p, q) in a.pixels().zip(b.pixels()) {
        let worst = png::worst_channel(&p.0, &q.0);
        counts[bounds.iter().position(|&bound| worst <= bound).unwrap()] += 1;
        black += (is_black(p) != is_black(q)) as usize;
    }
    let labels = ["0", "1", "2", "3-4", "5-8", "9-16", "17-32", "33-64", ">64"];
    let row: Vec<String> = labels
        .iter()
        .zip(counts)
        .map(|(label, count)| format!("{label}:{:.2}%", 100.0 * count as f64 / n))
        .collect();
    println!("{}  black in one only:{:.2}%", row.join(" "), 100.0 * black as f64 / n);
}
