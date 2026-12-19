use clap::Parser;
use rsfractal_mandelbrot::perturbation::OrbitValue;
use rsfractal_tools::state;

/// What the frame's interior costs, and whether its reference could stand in for
/// it. For each state: the reference's length and escape, the first index from
/// which its stored values repeat exactly with some period (and that period), the
/// BLA table's depth, and the share of the CPU render left at the iteration cap —
/// the pixels that iterate to the end of the budget.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

/// The smallest period `p` with which `values` ends in an exact repeat, and
/// the first index `i` with `values[i..] == values[i + p..]` shifted, if the
/// periodic tail spans at least two periods.
fn periodic_tail(values: &[OrbitValue]) -> Option<(usize, usize)> {
    let bits = |v: &OrbitValue| v.map(f32::to_bits);
    let n = values.len();
    let last = bits(values.last()?);
    // The most recent earlier occurrence of the last value is the candidate.
    let p = (1..n).find(|&p| bits(&values[n - 1 - p]) == last)?;
    let mut start = n - p;
    while start > 0 && bits(&values[start - 1]) == bits(&values[start - 1 + p]) {
        start -= 1;
    }
    (n - start >= 2 * p).then_some((start, p))
}

fn main() {
    for state in Args::parse().states {
        let m = state::ready(&state, None);
        let mut pixels = vec![0u8; m.width * m.height * 4];
        m.render(&mut pixels);
        let black = pixels.chunks(4).filter(|p| p[..3] == [0, 0, 0]).count();
        let share = 100.0 * black as f64 / (m.width * m.height) as f64;
        match m.active_orbit() {
            Some(orbit) => {
                let tail = periodic_tail(&orbit.values);
                println!(
                    "{state}: {} iterations, reference {} long, escapes at {}, periodic tail {:?}, BLA levels {}, {share:.1}% black",
                    m.max_iterations,
                    orbit.values.len(),
                    orbit.escape_iteration(),
                    tail.map(|(start, period)| format!("from {start} with period {period}")),
                    orbit.bla.levels(),
                )
            }
            None => println!("{state}: {} iterations, direct, {share:.1}% black", m.max_iterations),
        }
    }
}
