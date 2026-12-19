//! `deep_location <out_dir> <depth>...`: writes render states at zoom
//! 1e-<depth> beside a minibrot, `<out_dir>/minibrot_<depth>/state.json`.
//!
//! Deep views near minibrots are where the scaled f32 loops are under the most
//! strain: the reference passes within a minibrot's own tiny scale of zero once
//! a period, and with it the deltas of the pixels around it. This finds such a
//! view at any depth without a hand-picked coordinate. Starting beside the
//! Misiurewicz point `i`, where minibrots of every size sit at every distance,
//! it takes the period of the lowest-period nucleus within a ball (the first
//! `n` with `|z_n| < r·|dz_n/dc|`), finds that nucleus by Newton's method in
//! high precision, and estimates the minibrot's size and orientation, with
//! the library's `rsfractal_mandelbrot::nucleus`. The
//! distance from `i` is narrowed until the minibrot is about fifty times the
//! requested zoom, and the view is centred on the minibrot's own Seahorse
//! Valley, half on its boundary and half outside.
//!
//! Options: `--size WxH` (default 640x360), `--iterations N` (default: a
//! hundred times the minibrot's period, which is what the pixels beside it
//! take to escape), `--at RE,IM` (the view's centre in the minibrot's own
//! coordinates, as a point of the whole set: default Seahorse Valley,
//! -0.743643887037151,0.13182590420533; 0.25,0 is its cusp), `--scale F` (the
//! view's half-width in units of the minibrot's size, default 0.02).
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, Rendering};
use rsfractal_mandelbrot::nucleus::{ball_period, minibrot_size, nucleus};
use rsfractal_mandelbrot::perturbation::{complex_from_f64, to_f64_parts};
use rsfractal_mandelbrot::vector::Vector;
use rsfractal_mandelbrot::wide::Cx;
use rsfractal_tools::state;

fn main() {
    let mut args = std::env::args().skip(1);
    let out = args.next().expect("out_dir");
    let (mut width, mut height, mut iterations) = (640usize, 360usize, None);
    let (mut at, mut scale) = ((-0.743_643_887_037_151, 0.131_825_904_205_33), 0.02f64);
    let mut depths = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--size" => (width, height) = state::parse_size(args.next()),
            "--iterations" => iterations = Some(args.next().unwrap().parse::<usize>().unwrap()),
            "--at" => {
                let v = args.next().unwrap();
                let (re, im) = v.split_once(',').unwrap();
                at = (re.parse().unwrap(), im.parse().unwrap());
            }
            "--scale" => scale = args.next().unwrap().parse().unwrap(),
            depth => depths.push(depth.parse::<f64>().unwrap()),
        }
    }

    for depth in depths {
        // The minibrot's size is to be the zoom over `scale`.
        let wanted = depth + scale.log10();
        let bits = (depth * std::f64::consts::LOG2_10) as usize + 160;
        let misiurewicz = complex_from_f64(0.0, 1.0, bits);
        // Minibrots shrink faster than their distance from `i`: search the
        // distance, in log10, for the one whose minibrot has the wanted size.
        let (mut lo, mut hi) = (1.0f64, depth);
        let mut found = None;
        for _ in 0..40 {
            let mid = 0.5 * (lo + hi);
            let d = 10f64.powf(-mid);
            let c = &misiurewicz + complex_from_f64(0.6 * d, 0.8 * d, bits);
            let Some(minibrot) = ball_period(&c, 0.25 * d, 1_000_000).and_then(|p| nucleus(&c, p, f64::INFINITY))
            else {
                lo = mid;
                continue;
            };
            let (n, p) = (minibrot.c, minibrot.period);
            let s = minibrot_size(&n, p);
            let log10_size = s.log2_abs() / std::f64::consts::LOG2_10;
            eprintln!("distance 1e-{mid:.2}: period {p}, minibrot 1e{log10_size:.2}");
            if (log10_size + wanted).abs() < 0.5 {
                found = Some((n, p, s));
                break;
            }
            if -log10_size < wanted {
                lo = mid;
            } else {
                hi = mid;
            }
        }
        let Some((n, p, s)) = found else {
            eprintln!("depth {depth}: no minibrot found");
            continue;
        };
        let [sr, si] = s.to_f64();
        let wide_offset = Cx::new(at.0, at.1) * s;
        // The offset is far below f64's resolution of `i`, but not of itself.
        let [or, oi] = wide_offset.to_f64();
        let centre = &n + complex_from_f64(or, oi, bits);
        let zoom = scale * sr.hypot(si);

        let mut m = Mandelbrot::default();
        m.set_resolution(width, height);
        m.set_zoom(zoom);
        m.rendering = Rendering::Smooth;
        m.max_iterations = iterations.unwrap_or((100 * p).max(2000));
        let [re, im] = to_f64_parts(&centre);
        m.position = Vector::new(re as f32, im as f32);
        m.high_precision_position = Some(centre);
        let dir = format!("{out}/minibrot_{depth}");
        state::save(&dir, &m);
        println!("{dir}: period {p}, zoom {zoom:.3e}, {} iterations", m.max_iterations);
    }
}
