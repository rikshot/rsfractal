//! `closer <reference.png> <a.png> <b.png>`: which of two renders is nearer a
//! reference — for instance two GPU builds against the CPU render of the same
//! state, when a change moves pixels that already disagreed with it. For each
//! of `a` and `b`: the pixels that match the reference exactly, those off by
//! more than 16/255 in some channel, and the mean absolute channel error.
use rsfractal_tools::png;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: closer <reference.png> <a.png> <b.png>");
        std::process::exit(2);
    }
    for path in &args[2..] {
        let (reference, image) = png::open_pair(&args[1], path);
        let (mut exact, mut big, mut error) = (0usize, 0usize, 0u64);
        for (p, q) in reference.pixels().zip(image.pixels()) {
            let worst = png::worst_channel(&p.0, &q.0);
            exact += (worst == 0) as usize;
            big += (worst > 16) as usize;
            error += p.0.iter().zip(q.0).map(|(x, y)| x.abs_diff(y) as u64).sum::<u64>();
        }
        let n = reference.width() as usize * reference.height() as usize;
        println!(
            "{path}: {exact} exact ({:.3}%), {big} off by >16 ({:.3}%), mean channel error {:.4}",
            100.0 * exact as f64 / n as f64,
            100.0 * big as f64 / n as f64,
            error as f64 / (4 * n) as f64,
        );
    }
}
