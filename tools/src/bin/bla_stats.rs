use clap::Parser;
use rayon::prelude::*;
use rsfractal_mandelbrot::perturbation::{LoopTally, OrbitValue};
use rsfractal_tools::state::States;
use rsfractal_tools::sweep::tallies;
use rsfractal_tools::timing::quantile;

/// Shows where a perturbation frame's time goes, on the CPU and GPU alike.
///
/// Prints each state's reference and BLA table, the share of pixels at the
/// iteration cap, and the loop's counts per pixel. `passes` is what a pixel
/// costs: one per exact step, BLA run or LA row (`rows`).
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[command(flatten)]
    states: States,
}

/// Start and period of the exact repeat that `values` ends in, if it lasts two periods.
fn periodic_tail(values: &[OrbitValue]) -> Option<(usize, usize)> {
    let bits = |v: &OrbitValue| v.map(f32::to_bits);
    let n = values.len();
    let last = bits(values.last()?);
    let p = (1..n).find(|&p| bits(&values[n - 1 - p]) == last)?;
    let mut start = n - p;
    while start > 0 && bits(&values[start - 1]) == bits(&values[start - 1 + p]) {
        start -= 1;
    }
    (n - start >= 2 * p).then_some((start, p))
}

fn quantiles(mut values: Vec<u64>) -> String {
    values.sort_unstable();
    [0.5, 0.9, 0.99, 0.999, 1.0]
        .map(|q| format!("p{}={}", q * 100.0, quantile(&values, q)))
        .join(" ")
}

fn main() {
    for (name, m) in Args::parse().states.ready() {
        let (cap, pixels) = (m.max_iterations as u64, m.width * m.height);
        let percent = |part: u64, whole: u64| 100.0 * part as f64 / whole.max(1) as f64;
        let share = |n: usize| percent(n as u64, pixels as u64);
        print!("{name}: {}x{}, budget {cap}, ", m.width, m.height);
        let (Some(orbit), Some(tallies)) = (m.active_orbit(), tallies(&m)) else {
            let capped = m.escape_data().iter().filter(|p| p.1 as u64 >= cap).count();
            println!("drawn directly; at the cap {:.3}%", share(capped));
            continue;
        };
        let mut each = vec![(0, 0); pixels];
        let tally = (each.par_iter_mut().zip(tallies))
            .map(|(pixel, tally)| {
                *pixel = (tally.iterations, tally.passes);
                tally
            })
            .reduce(LoopTally::default, |a, b| a.merge(&b));

        println!(
            "reference {} long, escapes at {}, watched {}, {}; table {} levels, {} runs of two",
            orbit.values.len(),
            orbit.escape_iteration(),
            orbit.watches_interior(),
            periodic_tail(&orbit.values).map_or("no periodic tail".into(), |(start, period)| {
                format!("periodic from {start} with period {period}")
            }),
            orbit.bla.levels(),
            orbit.bla.level0(),
        );
        let past = |part: u64| share(each.iter().filter(|p| p.0 * part >= cap).count());
        let capped = each.iter().filter(|p| p.0 >= cap).map(|p| p.1).sum();
        println!(
            "    at the cap {:.3}%, past half {:.3}%, past a quarter {:.3}%; capped pixels' share of passes {:.2}%",
            past(1),
            past(2),
            past(4),
            percent(capped, tally.passes),
        );
        let per = |count: u64| count as f64 / tally.pixels as f64;
        println!(
            "    per pixel: {:.1} iterations, {:.0} of them its head start, {:.1} passes, {:.1} lookups, \
             {:.2} runs covering {:.1} iterations, {:.2} rows covering {:.1}, {:.2} rebases, \
             {:.3} rescaled ({:.3} for d out of range)",
            per(tally.iterations),
            m.perturbation_basis().starts.map_or(0.0, |starts| starts.mean_skip()),
            per(tally.passes),
            per(tally.lookups),
            per(tally.runs_taken()),
            per(tally.covered()),
            per(tally.rows),
            per(tally.row_iterations),
            per(tally.rebases),
            per(tally.rescaled),
            per(tally.out_of_range),
        );
        println!("    iterations: {}", quantiles(each.iter().map(|p| p.0).collect()));
        println!("    passes: {}", quantiles(each.iter().map(|p| p.1).collect()));
        let histogram: Vec<String> = tally
            .runs
            .iter()
            .enumerate()
            .filter(|&(_, &n)| n > 0)
            .map(|(j, &n)| format!("{}:{:.2}", 1u64 << j, per(n)))
            .collect();
        println!("    runs per pixel by length: {}", histogram.join(" "));
    }
}
