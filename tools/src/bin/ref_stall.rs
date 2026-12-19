use std::sync::Arc;

use clap::Parser;
use rsfractal_mandelbrot::mandelbrot::{MAX_ITERATIONS, Mandelbrot, WHEEL_ZOOM};
use rsfractal_mandelbrot::perturbation::compute_reference_orbit;
use rsfractal_tools::state;
use rsfractal_tools::timing::{median, median_of, time};

/// How long the reference work — the search, the orbit and its BLA table —
/// holds up a frame, for each state at each budget, cold and under the
/// interactive moves that follow.
///
/// Every action starts from the state brought up to date at the budget
/// (`cold`), and times each `update_perturbation_state` the move makes, as
/// the GUI makes one a frame:
///
/// - `cold`: the first update of a freshly loaded state.
/// - `orbit`: `compute_reference_orbit` alone at the reference `cold` picked,
///   its table included: what is left of `cold` once the search is gone.
/// - `budget`: the budget doubled, as one step of the panel's slider does
///   (not at the cap).
/// - `in` / `out`: 24 wheel notches towards, or away from, a point at
///   (0.8, 0.3) of the frame, each `0.997^40` as egui scrolls a line.
/// - `pan`: 40 drags of a tenth of the width.
/// - `click`: the web app's click, a 4x zoom recentred on (0.8, 0.3).
/// - `rotate`: a turn of the slider, which re-places the reference.
///
/// For each action prints the worst single update (the stall) and, after
/// `/`, the sum over the move, both medians over the runs, and
/// `[s searches, t tables]`: how many updates replaced the orbit and how many
/// only rebuilt its table.
///
/// `--deferred` makes each update the GUI's own: the deferred update on the
/// calling thread, its job run (here, waited for) and adopted. It prints the
/// worst time the calling thread spent, then after `|` the worst and the
/// summed time waited for jobs: what the window now shows a stale frame for.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Play each action this many times.
    #[arg(long, value_name = "N", default_value_t = 3)]
    runs: usize,
    /// The budgets to try.
    #[arg(long, value_name = "N,...", value_delimiter = ',', default_values_t = [1 << 17, 1 << 21, MAX_ITERATIONS])]
    budgets: Vec<usize>,
    /// Play these actions alone, beside `cold`.
    #[arg(long, value_name = "ACTION,...", value_delimiter = ',',
        value_parser = ["cold", "orbit", "budget", "in", "out", "pan", "click", "rotate"])]
    only: Vec<String>,
    /// Update as the GUI does, off the calling thread.
    #[arg(long)]
    deferred: bool,
    /// Saved views: a `state.json`, or the directory holding one.
    #[arg(required = true, value_name = "STATE")]
    states: Vec<String>,
}

/// One step of a move, applied to the view before each update.
type Step = Box<dyn Fn(&mut Mandelbrot)>;
const AT: (f64, f64) = (0.8, 0.3);

/// What one move cost: the worst and summed time on the calling thread, the
/// worst and summed time waited for jobs (deferred only), and how many
/// updates searched and how many rebuilt a table.
#[derive(Clone, Copy, Default)]
struct Cost {
    worst: f64,
    total: f64,
    worst_wait: f64,
    waited: f64,
    searches: usize,
    tables: usize,
}

/// One move: `step` applied `steps` times, each followed by an update.
fn play(warm: &Mandelbrot, steps: usize, step: impl Fn(&mut Mandelbrot), deferred: bool) -> Cost {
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
                let (t, update) = time(|| job.run());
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

    for state in &states {
        let loaded = state::load(state, None);
        let name = state::name(state);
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
                let (re, im) = warm.reference_offset();
                // `Mandelbrot::max_delta`, which the search builds the table for.
                let max_delta = re.hypot(im) + warm.zoom.x.hypot(warm.zoom.y);
                let median = median_of(runs, || {
                    time(|| compute_reference_orbit(orbit.center(), budget, warm.bailout, max_delta)).0
                });
                print!("  orbit {median:8.1}");
            }
            let (w, h) = (warm.width as f32, warm.height as f32);
            let notch = WHEEL_ZOOM.powi(40);
            let actions: [(&str, usize, Step); 6] = [
                (
                    "budget",
                    1,
                    Box::new(|m: &mut Mandelbrot| m.max_iterations = (m.max_iterations * 2).min(MAX_ITERATIONS)),
                ),
                (
                    "in",
                    24,
                    Box::new(move |m: &mut Mandelbrot| m.zoom_toward(AT.0, AT.1, notch)),
                ),
                (
                    "out",
                    24,
                    Box::new(move |m: &mut Mandelbrot| m.zoom_toward(AT.0, AT.1, 1.0 / notch)),
                ),
                (
                    "pan",
                    40,
                    Box::new(|m: &mut Mandelbrot| m.pan(-0.1 * m.width as f64, 0.0)),
                ),
                (
                    "click",
                    1,
                    Box::new(move |m: &mut Mandelbrot| m.zoom(AT.0 as f32 * w, AT.1 as f32 * h, 0.25)),
                ),
                (
                    "rotate",
                    1,
                    Box::new(|m: &mut Mandelbrot| {
                        m.rotation += 0.5;
                        m.replace_reference();
                    }),
                ),
            ];
            for (action, steps, step) in &actions {
                if !wanted(action) || (*action == "budget" && budget >= MAX_ITERATIONS) {
                    continue;
                }
                let results: Vec<Cost> = (0..runs).map(|_| play(&warm, *steps, step, deferred)).collect();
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
