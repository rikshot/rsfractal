use std::sync::Arc;

use clap::Parser;
use rsfractal_mandelbrot::flight::Flight;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::OrbitValue;
use rsfractal_tools::state;

/// Replays the benchmark flight (`rsfractal_mandelbrot::flight`) with a window
/// following it, as the GUI flies it, and prints the route.
///
/// A line a frame, from the steering view; and at the end, how many of the
/// window's frames were drawn with the steering's reference.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[arg(default_value_t = 1500)]
    frames: usize,
    /// The window's width.
    #[arg(long, env = "FLIGHT_W", value_name = "W", default_value_t = 1280)]
    width: usize,
    /// The window's height.
    #[arg(long, env = "FLIGHT_H", value_name = "H", default_value_t = 720)]
    height: usize,
    /// Write the window's state to `DIR/frame_NNNN/state.json` as it goes, for
    /// the headless renderer and `ground_truth`.
    #[arg(long, env = "FLIGHT_DUMP", value_name = "DIR")]
    dump: Option<String>,
    /// The frames from one such state to the next.
    #[arg(long, env = "FLIGHT_DUMP_EVERY", value_name = "N", default_value_t = 100)]
    dump_every: usize,
}

fn main() {
    let Args {
        frames,
        width: w,
        height: h,
        dump,
        dump_every,
    } = Args::parse();

    let mut flight = Flight::new();
    let mut window = Mandelbrot::default();
    window.set_resolution(w, h);
    let (mut shared, mut own, mut searches) = (0, 0, 0);
    let mut last_window_ref: Option<*const Vec<OrbitValue>> = None;

    for frame in 0..frames {
        let alive = flight.advance(&mut window);
        // The GUI's frame: the window's own perturbation update.
        window.update_perturbation_state();
        let steering = flight.steering();
        let (deep, capped, tail) = flight
            .last_probe()
            .map_or((0, 1.0, 0), |probe| (probe.deep, probe.capped, probe.tail));

        if let Some(orbit) = window.active_orbit() {
            let values = Arc::as_ptr(&orbit.values);
            let same = steering
                .active_orbit()
                .is_some_and(|s| Arc::ptr_eq(&s.values, &orbit.values));
            if same {
                shared += 1
            } else {
                own += 1
            }
            if last_window_ref != Some(values) && !same {
                searches += 1;
            }
            last_window_ref = Some(values);
        }

        if let Some(dir) = &dump
            && frame % dump_every == 0
        {
            state::save(&format!("{dir}/frame_{frame:04}"), &window);
        }

        let hp = steering.high_precision_position.as_ref().map(|hp| format!("{hp:?}"));
        println!(
            "{frame} pos={:08x},{:08x} hp={:?} zoom={:016x} iters={} active={} ref={:016x},{:016x} aim={:016x},{:016x} deep={deep} capped={capped} tail={tail}",
            steering.position.x.to_bits(),
            steering.position.y.to_bits(),
            hp,
            steering.zoom.x.to_bits(),
            steering.max_iterations,
            steering.perturbation_active(),
            steering.reference_offset().0.to_bits(),
            steering.reference_offset().1.to_bits(),
            flight.aim().re.to_bits(),
            flight.aim().im.to_bits(),
        );
        if !alive {
            break;
        }
    }
    eprintln!(
        "window {w}x{h}: deep frames drawn with the steering's reference {shared}, with its own {own}; own searches {searches}"
    );
}
