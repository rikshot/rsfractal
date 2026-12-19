//! `compare <a.png> <b.png>`: the share of pixels that differ at all, and by more
//! than 16/255 in some channel.
use rsfractal_tools::png;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let (a, b) = png::open_pair(&args[1], &args[2]);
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
