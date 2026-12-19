//! The benchmark flight (`rsfractal_mandelbrot::flight`), with a window of
//! FLIGHT_W x FLIGHT_H following it, as the GUI flies it. Prints the route
//! (from the steering view) and, per frame, whether the window drew with the
//! steering's reference. With FLIGHT_DUMP=<dir>, also writes the window's
//! state every FLIGHT_DUMP_EVERY frames (default 100) to
//! <dir>/frame_NNNN/state.json, for the headless renderer and ground_truth.
use std::sync::Arc;

use rsfractal_mandelbrot::flight::Flight;
use rsfractal_mandelbrot::mandelbrot::Mandelbrot;
use rsfractal_mandelbrot::perturbation::OrbitValue;
use rsfractal_tools::state;

fn main() {
    let frames: usize = std::env::args().nth(1).map_or(1500, |s| s.parse().unwrap());
    let size = |name: &str, default: usize| std::env::var(name).map_or(default, |v| v.parse().unwrap());
    let (w, h) = (size("FLIGHT_W", 1280), size("FLIGHT_H", 720));

    let mut flight = Flight::new();
    let mut window = Mandelbrot::default();
    window.set_resolution(w, h);
    let (mut shared, mut own, mut searches) = (0, 0, 0);
    let mut last_window_ref: Option<*const Vec<OrbitValue>> = None;
    let dump = std::env::var("FLIGHT_DUMP").ok();
    let dump_every = size("FLIGHT_DUMP_EVERY", 100);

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
