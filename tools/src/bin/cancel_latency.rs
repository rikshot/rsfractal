//! `cancel_latency [--budget N] [--after MS,MS,...] [--lead MS] <state>...`:
//! how soon reference work and a render stop once cancelled, and what
//! reference work left running costs the frames rendered beside it.
//!
//! For each state:
//!
//! - `job`: the reference job a GUI frame starts for the freshly loaded view,
//!   at the state's budget or `--budget`, run to the end, then again
//!   cancelled after each delay of `--after` (default 10, 100 and 1000 ms)
//!   shorter than that: how long it ran on past the cancel, and that it
//!   returned nothing.
//! - `beside`: the frame the flight starts from, the default view at the
//!   state's size, rendered 11 times from `--lead` (default 50) ms into
//!   that job left running, as starting the flight used to leave it, and 11
//!   times once it is cancelled: medians, against the frame alone.
//! - `render`: the state at its own budget, its reference in place, the
//!   medians of 11 renders through `render` and 11 through
//!   `render_cancellable` with a token nothing sets, interleaved: what being
//!   cancellable costs. Then cancelled after each delay shorter.
//!
//! Every time is wall time on a shared thread pool: run it under
//! `tools/perf_lock.py exclusive`.
use std::thread;
use std::time::{Duration, Instant};

use rsfractal_mandelbrot::cancel::Cancel;
use rsfractal_mandelbrot::mandelbrot::{Mandelbrot, PIXEL_CENTRE, ReferenceJob};
use rsfractal_tools::state;
use rsfractal_tools::timing::{median, median_of, time};

fn sleep(ms: f64) {
    thread::sleep(Duration::from_secs_f64(ms / 1000.0));
}

/// Runs `job` on a thread of its own, cancelling it after `after` ms: how many
/// it ran on past the cancel, and whether it returned a reference anyway.
fn cancelled_after(job: ReferenceJob, after: f64) -> (f64, bool) {
    let cancel = job.cancel_token();
    let running = thread::spawn(move || job.run());
    sleep(after);
    cancel.cancel();
    let (late, answer) = time(|| running.join().expect("the job panicked"));
    (late, answer.is_some())
}

/// The render, cancelled from another thread `after` ms in: how many it ran on
/// past the cancel, and whether it finished all the same.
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

/// The medians of 11 renders through `render` and 11 through
/// `render_cancellable` with a token nothing sets, interleaved.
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
    let mut args = std::env::args().skip(1);
    let mut budget = None;
    let mut afters = vec![10.0, 100.0, 1000.0];
    let mut lead = 50.0;
    let mut states = Vec::new();
    while let Some(arg) = args.next() {
        match arg.as_str() {
            "--budget" => budget = Some(args.next().expect("--budget N").parse::<usize>().unwrap()),
            "--lead" => lead = args.next().expect("--lead MS").parse().unwrap(),
            "--after" => {
                afters = args
                    .next()
                    .expect("--after MS,MS")
                    .split(',')
                    .map(|a| a.parse().unwrap())
                    .collect()
            }
            _ => states.push(arg),
        }
    }

    for state in &states {
        let mut cold = state::load(state, None);
        if let Some(budget) = budget {
            cold.max_iterations = budget;
        }
        println!("{state} at a budget of {}:", cold.max_iterations);
        // The view as the GUI hands it to a job: its centre brought up to
        // date, the reference work outstanding.
        if !cold.update_perturbation_state_deferred() {
            println!("  no reference work: the view is too shallow, or served");
            continue;
        }

        let (alone, answer) = time(|| cold.reference_job().run());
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

        // What the flight draws first, on the pool the job runs on.
        let mut reset = Mandelbrot::default();
        reset.set_resolution(cold.width, cold.height);
        reset.update_perturbation_state();
        let mut pixels = vec![0u8; reset.width * reset.height * 4];
        let alone_frame = median_of(11, || time(|| reset.render(&mut pixels)).0);
        if lead < alone {
            for cancel in [false, true] {
                let job = cold.reference_job();
                let token = job.cancel_token();
                let running = thread::spawn(move || job.run());
                sleep(lead);
                if cancel {
                    token.cancel();
                }
                let beside = median_of(11, || time(|| reset.render(&mut pixels)).0);
                let answered = running.join().expect("the job panicked").is_some();
                let left = if cancel { "cancelled" } else { "left running" };
                let answered = if answered { "it answered" } else { "it returned nothing" };
                println!("  reset frame beside the job {left}: {beside:.1} ms (alone {alone_frame:.1} ms), {answered}");
            }
        }

        let warm = state::ready(state, None);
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
