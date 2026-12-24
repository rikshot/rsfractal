use std::sync::Arc;

use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::{MAX_ITERATIONS, Mandelbrot, WHEEL_ZOOM};
use rsfractal_mandelbrot::perturbation::compute_reference_orbit;
use rsfractal_tools::at_least_one;
use rsfractal_tools::state::States;
use rsfractal_tools::timing::{median, median_of, median_time, time};

/// Measures how long reference work (the search, the orbit and its BLA table)
/// holds up a frame, for each state and budget.
///
/// - `cold`: the first update of a loaded state
/// - `orbit`: the orbit and table alone
/// - `budget`: the budget doubled
/// - `in`, `out`: 24 wheel notches
/// - `pan`: 40 drags of a tenth of the width
/// - `click`: a double click
/// - `rotate`: one rotation
///
/// Prints `worst/total[searches,tables]`: the slowest update and the sum, in ms,
/// and how many updates replaced the orbit or only rebuilt its table.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Repeat each action N times, for medians.
    #[arg(long, value_name = "N", default_value_t = 3, value_parser = at_least_one())]
    runs: usize,
    /// Iteration budgets to try.
    #[arg(long, value_name = "N,...", value_delimiter = ',', default_values_t = [1 << 17, 1 << 21, MAX_ITERATIONS])]
    budgets: Vec<usize>,
    /// Run only these actions; `cold` always runs.
    #[arg(long, value_name = "ACTION,...", value_delimiter = ',',
        value_parser = ["cold", "orbit", "budget", "in", "out", "pan", "click", "rotate"])]
    only: Vec<String>,
    /// Do the work in jobs, as the GUI does, and add `|worst/total` time spent
    /// waiting for them.
    #[arg(long)]
    deferred: bool,
    #[command(flatten)]
    states: States,
}

const AT: (f64, f64) = (0.8, 0.3);

type Step = fn(&mut Mandelbrot);

const MOVES: [(&str, usize, Step); 6] = [
    ("budget", 1, |m| {
        m.max_iterations = (m.max_iterations * 2).min(MAX_ITERATIONS)
    }),
    ("in", 24, |m| m.zoom_toward(AT.0, AT.1, WHEEL_ZOOM.powi(40))),
    ("out", 24, |m| m.zoom_toward(AT.0, AT.1, 1.0 / WHEEL_ZOOM.powi(40))),
    ("pan", 40, |m| m.pan(-0.1 * m.width as f64, 0.0)),
    ("click", 1, |m| m.zoom_toward(AT.0, AT.1, 0.25)),
    ("rotate", 1, |m| {
        m.rotation += 0.5;
        m.replace_reference();
    }),
];

/// Times in ms; the waits are for jobs.
#[derive(Clone, Copy, Default)]
struct Cost {
    worst: f64,
    total: f64,
    worst_wait: f64,
    waited: f64,
    searches: usize,
    tables: usize,
}

fn play(warm: &Mandelbrot, steps: usize, step: Step, deferred: bool) -> Cost {
    let mut m = warm.clone();
    let mut cost = Cost::default();
    for _ in 0..steps {
        step(&mut m);
        let before = m.active_orbit().cloned();
        if deferred {
            let (mut ui, mut wait) = (0.0, 0.0);
            loop {
                let (t, job) = time(|| m.update_perturbation_state_deferred().then(|| m.reference_job()));
                ui += t;
                let Some(job) = job else { break };
                let (t, update) = time(|| job.run(None));
                wait += t;
                m.adopt_reference(update.expect("a deep view's job settles on a reference"));
            }
            cost.worst = cost.worst.max(ui);
            cost.total += ui;
            cost.worst_wait = cost.worst_wait.max(wait);
            cost.waited += wait;
        } else {
            let (t, ()) = time(|| m.update_perturbation_state());
            cost.worst = cost.worst.max(t);
            cost.total += t;
        }
        match (before, m.active_orbit()) {
            (Some(a), Some(b)) if Arc::ptr_eq(&a.values, &b.values) => cost.tables += !Arc::ptr_eq(&a, b) as usize,
            (_, Some(_)) => cost.searches += 1,
            _ => {}
        }
    }
    cost
}

fn main() {
    let Args {
        runs,
        budgets,
        only,
        deferred,
        states,
    } = Args::parse();
    let wanted = |action: &str| only.is_empty() || only.iter().any(|a| a == action);

    for (name, loaded) in states.load() {
        for &budget in &budgets {
            let mut cold = loaded.clone();
            cold.max_iterations = budget;
            let search = median_of(runs, || {
                let mut m = cold.clone();
                time(|| m.update_perturbation_state()).0
            });
            let mut warm = cold;
            warm.update_perturbation_state();
            let Some(orbit) = warm.active_orbit().cloned() else {
                println!("{name:<20} {budget:>8}: not perturbed");
                continue;
            };
            print!(
                "{name:<20} {budget:>8} ref {:>8}/{:<8}: cold {search:8.1}",
                orbit.escape_iteration(),
                orbit.values.len(),
            );
            if wanted("orbit") {
                let max_delta = warm.max_delta(warm.reference_offset());
                let median = median_time(runs, || {
                    compute_reference_orbit(orbit.center(), budget, warm.bailout, max_delta)
                });
                print!("  orbit {median:8.1}");
            }
            for (action, steps, step) in MOVES {
                if !wanted(action) || (action == "budget" && budget >= MAX_ITERATIONS) {
                    continue;
                }
                let results: Vec<Cost> = (0..runs).map(|_| play(&warm, steps, step, deferred)).collect();
                let field = |f: fn(&Cost) -> f64| median(results.iter().map(f).collect());
                let (searches, tables) = (results[0].searches, results[0].tables);
                print!("  {action} {:7.1}/{:<7.1}", field(|c| c.worst), field(|c| c.total));
                if deferred {
                    print!("|{:7.1}/{:<7.1}", field(|c| c.worst_wait), field(|c| c.waited));
                }
                print!("[{searches},{tables}]");
            }
            println!();
        }
    }
}
