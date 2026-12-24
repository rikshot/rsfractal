use std::thread;
use std::time::{Duration, Instant};

use clap::Parser;
use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PIXEL_CENTRE, ReferenceJob};
use rsfractal_tools::state::States;
use rsfractal_tools::timing::{median, median_time, time};

/// Measures how soon reference jobs and renders stop once cancelled, how much a
/// job slows the renders beside it, and what `render_cancellable` costs.
///
/// Run it under `tools/perf_lock.py exclusive`: it measures wall time.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    /// Budget for the reference job, instead of the state's.
    #[arg(long, value_name = "N")]
    budget: Option<usize>,
    /// Delays before cancelling.
    #[arg(long, value_name = "MS,...", value_delimiter = ',', default_value = "10,100,1000")]
    after: Vec<f64>,
    /// How long the job runs before the renders beside it start.
    #[arg(long, value_name = "MS", default_value_t = 50.0)]
    lead: f64,
    #[command(flatten)]
    states: States,
}

fn sleep(ms: f64) {
    thread::sleep(Duration::from_secs_f64(ms / 1000.0));
}

/// Returns the ms until it stopped, and whether it still gave a reference.
fn cancelled_after(job: ReferenceJob, after: f64) -> (f64, bool) {
    let cancel = Cancel::new();
    let stop = cancel.clone();
    let running = thread::spawn(move || job.run(Some(&stop)));
    sleep(after);
    cancel.cancel();
    let (late, answer) = time(|| running.join().expect("the job panicked"));
    (late, answer.is_some())
}

/// Returns the ms until it stopped, and whether it still finished.
fn render_cancelled(m: &Mandelbrot, after: f64) -> (f64, bool) {
    let mut pixels = vec![0u8; m.width * m.height * 4];
    let cancel = Cancel::new();
    thread::scope(|scope| {
        let canceller = scope.spawn(|| {
            sleep(after);
            cancel.cancel();
            Instant::now()
        });
        let drawn = m.render_cancellable(&mut pixels, PIXEL_CENTRE, Some(&cancel)).is_ok();
        let ended = Instant::now();
        let cancelled = canceller.join().expect("the canceller panicked");
        (ended.saturating_duration_since(cancelled).as_secs_f64() * 1000.0, drawn)
    })
}

fn render_medians(m: &Mandelbrot) -> (f64, f64) {
    let mut pixels = vec![0u8; m.width * m.height * 4];
    let cancel = Cancel::new();
    let (plain, cancellable) = (0..11)
        .map(|_| {
            let (plain, ()) = time(|| m.render(&mut pixels));
            let (cancellable, drawn) = time(|| m.render_cancellable(&mut pixels, PIXEL_CENTRE, Some(&cancel)));
            drawn.expect("nothing cancels it");
            (plain, cancellable)
        })
        .unzip();
    (median(plain), median(cancellable))
}

fn main() {
    let Args {
        budget,
        after: afters,
        lead,
        states,
    } = Args::parse();

    for (name, loaded) in states.load() {
        let mut cold = loaded.clone();
        if let Some(budget) = budget {
            cold.max_iterations = budget;
        }
        println!("{name} at a budget of {}:", cold.max_iterations);
        if !cold.update_perturbation_state_deferred() {
            println!("  no reference work: the view is too shallow, or served");
            continue;
        }

        let (alone, answer) = time(|| cold.reference_job().run(None));
        answer.expect("an uncancelled job answers");
        println!("  job alone: {alone:.1} ms");
        for &after in afters.iter().filter(|&&after| after < alone) {
            let (late, answered) = cancelled_after(cold.reference_job(), after);
            let answered = if answered {
                "RETURNED A REFERENCE"
            } else {
                "returned nothing"
            };
            println!("  job cancelled at {after:.1} ms: stopped {late:.1} ms later, {answered}");
        }

        let mut reset = Mandelbrot::default();
        reset.set_resolution(cold.width, cold.height);
        reset.update_perturbation_state();
        let mut pixels = vec![0u8; reset.width * reset.height * 4];
        let alone_frame = median_time(11, || reset.render(&mut pixels));
        if lead < alone {
            for cancel in [false, true] {
                let job = cold.reference_job();
                let token = Cancel::new();
                let stop = token.clone();
                let running = thread::spawn(move || job.run(Some(&stop)));
                sleep(lead);
                if cancel {
                    token.cancel();
                }
                let beside = median_time(11, || reset.render(&mut pixels));
                let answered = running.join().expect("the job panicked").is_some();
                let left = if cancel { "cancelled" } else { "left running" };
                let answered = if answered { "it answered" } else { "it returned nothing" };
                println!("  reset frame beside the job {left}: {beside:.1} ms (alone {alone_frame:.1} ms), {answered}");
            }
        }

        let mut warm = loaded;
        warm.update_perturbation_state();
        let (plain, cancellable) = render_medians(&warm);
        println!(
            "  render at budget {}: {plain:.1} ms through render, {cancellable:.1} ms cancellable (medians of 11)",
            warm.max_iterations
        );
        for &after in afters.iter().filter(|&&after| after < plain) {
            let (late, drawn) = render_cancelled(&warm, after);
            let drawn = if drawn { "FINISHED" } else { "gave up" };
            println!("  render cancelled at {after:.1} ms: stopped {late:.1} ms later, {drawn}");
        }
    }
}
