use clap::Parser;
use rsfractal_tools::png;

/// The share of pixels of two PNGs that differ at all, and by more than 16/255
/// in some channel.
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
    let (mut any, mut big) = (0, 0);
    for (p, q) in a.pixels().zip(b.pixels()) {
        let worst = png::worst_channel(&p.0, &q.0);
        any += (worst > 0) as usize;
        big += (worst > 16) as usize;
    }
    println!(
        "{:6.2}% differ, {:6.2}% by >16/255",
        100.0 * any as f64 / n,
        100.0 * big as f64 / n
    );
}
