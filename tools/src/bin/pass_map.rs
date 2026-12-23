use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::mandelbrot::pixel_centre;
use rsfractal_mandelbrot::perturbation::tally_perturbation;
use rsfractal_tools::{state, timing};

/// Where a perturbation frame's GPU time goes, from the CPU loop the GPU's runs
/// operation for operation. Per state: the escape counts' quantiles and the share
/// of pixels at the cap or past half of it, the loop's passes per pixel (the cost
/// of one) and their quantiles, and the SIMD efficiency a GPU draws them with:
/// the mean passes of a tile of 32 pixels over its slowest pixel's, for tiles of
/// 8x4 and 4x8, since a SIMD group runs until its last lane is done.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

fn quantiles(values: &[u64]) -> String {
    let mut sorted = values.to_vec();
    sorted.sort_unstable();
    [0.5, 0.9, 0.99, 0.999, 1.0]
        .iter()
        .map(|&q| format!("p{}={}", q * 100.0, timing::quantile(&sorted, q)))
        .collect::<Vec<_>>()
        .join(" ")
}

/// Mean over max of `passes` in tiles of `tw` x `th`, weighted by the tiles'
/// cost: the share of lane time doing work.
fn efficiency(passes: &[u64], width: usize, height: usize, tw: usize, th: usize) -> f64 {
    let (mut work, mut cost) = (0u64, 0u64);
    for ty in (0..height).step_by(th) {
        for tx in (0..width).step_by(tw) {
            let (mut sum, mut max, mut lanes) = (0, 0, 0);
            for y in ty..(ty + th).min(height) {
                for x in tx..(tx + tw).min(width) {
                    let p = passes[y * width + x];
                    sum += p;
                    max = max.max(p);
                    lanes += 1;
                }
            }
            work += sum;
            cost += max * lanes;
        }
    }
    work as f64 / cost.max(1) as f64
}

fn main() {
    for state in Args::parse().states {
        let m = state::ready(&state, None);
        let name = state::name(&state);
        let Some(orbit) = m.active_orbit() else {
            println!("{name}: drawn directly");
            continue;
        };
        let basis = m.perturbation_basis(m.width as f64, m.height as f64);
        let tallies: Vec<(u64, u64)> = (0..m.width * m.height)
            .into_par_iter()
            .map(|index| {
                let (x, y) = pixel_centre(index, m.width);
                let tally = tally_perturbation(
                    orbit,
                    basis.at(x, y),
                    basis.scale_exponent,
                    m.max_iterations,
                    m.bailout,
                    basis.start.as_ref(),
                );
                (tally.iterations, tally.passes)
            })
            .collect();
        let iterations: Vec<u64> = tallies.iter().map(|t| t.0).collect();
        let passes: Vec<u64> = tallies.iter().map(|t| t.1).collect();
        let cap = m.max_iterations as u64;
        let share =
            |f: &dyn Fn(u64) -> bool| iterations.iter().filter(|&&n| f(n)).count() as f64 / iterations.len() as f64;
        let capped_passes: u64 = tallies.iter().filter(|t| t.0 >= cap).map(|t| t.1).sum();
        let all_passes: u64 = passes.iter().sum();
        println!(
            "{name}: {}x{}, budget {cap}, orbit {}; at the cap {:.3}%, past half {:.3}%, past a quarter {:.3}%; \
             capped pixels' share of passes {:.2}%",
            m.width,
            m.height,
            orbit.values.len(),
            100.0 * share(&|n| n >= cap),
            100.0 * share(&|n| n * 2 >= cap),
            100.0 * share(&|n| n * 4 >= cap),
            100.0 * capped_passes as f64 / all_passes.max(1) as f64,
        );
        println!("    iterations: {}", quantiles(&iterations));
        println!(
            "    passes: mean {:.1}, {}",
            all_passes as f64 / passes.len() as f64,
            quantiles(&passes)
        );
        println!(
            "    SIMD efficiency: 8x4 {:.3}, 4x8 {:.3}",
            efficiency(&passes, m.width, m.height, 8, 4),
            efficiency(&passes, m.width, m.height, 4, 8),
        );
    }
}
