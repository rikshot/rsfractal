//! `recolour [frames] [--every N] [--images DIR]`: how much of the benchmark
//! flight's frame each colour mapping repaints when the iteration budget moves.
//!
//! Flies the benchmark route as `flight_route` does, with a window of FLIGHT_W
//! x FLIGHT_H (default 320 x 180) following it. At every frame where the budget
//! changed, the window's view is coloured under the previous budget and under
//! the new one, by each mapping, on the CPU. A pixel that escaped under both is
//! the same pixel of the same view: if its colour moved, the budget alone moved
//! it. That is the recolouring counted, apart from the pixels the new budget
//! lets escape, which are new detail. `--every N` also samples every Nth frame
//! for the frame-to-frame change of the whole picture, by mapping, so a budget
//! step shows against the zoom's own motion. `--images DIR` writes the frame
//! with the largest change, before and after, under each mapping.
//!
//! Prints a line per budget change and a summary per mapping: the changes, the
//! share of surviving pixels recoloured at all and by more than 16/255, and the
//! mean hue turn among them in degrees (Oklch).
use rsfractal_mandelbrot::antialias::srgb_decode_table;
use rsfractal_mandelbrot::flight::Flight;
use rsfractal_mandelbrot::gamut;
use rsfractal_mandelbrot::mandelbrot::{EscapeFrame, Mandelbrot, Mapping};
use rsfractal_tools::png;

const MAPPINGS: [Mapping; 3] = [Mapping::Budget, Mapping::Cyclic, Mapping::Linear];

/// The frame the budget recoloured most: the share of it, and the view and its
/// escapes under the old budget and the new.
type Largest = (f64, [(Mandelbrot, EscapeFrame); 2]);

/// `frame`, `m`'s own, coloured by `mapping` instead of `m`'s.
fn coloured(m: &Mandelbrot, frame: &EscapeFrame, mapping: Mapping) -> Vec<[u8; 4]> {
    let mut m = m.clone();
    m.mapping = mapping;
    let mut pixels = vec![[0u8; 4]; frame.escape.len()];
    m.colour_escapes(frame, pixels.as_flattened_mut());
    pixels
}

/// Oklch hue, in degrees, of an sRGB pixel.
fn hue(p: [u8; 4]) -> f64 {
    let linear = |v: u8| srgb_decode_table()[v as usize] as f64;
    let [_, a, b] = gamut::oklab([linear(p[0]), linear(p[1]), linear(p[2])]);
    b.atan2(a).to_degrees()
}

#[derive(Default)]
struct Tally {
    changes: usize,
    survivors: usize,
    recoloured: usize,
    far: usize,
    hue_turn: f64,
    worst: f64,
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let flag = |name: &str| {
        args.iter()
            .position(|a| a == name)
            .and_then(|i| args.get(i + 1))
            .cloned()
    };
    let frames: usize = args
        .first()
        .filter(|a| !a.starts_with("--"))
        .map_or(1500, |s| s.parse().expect("frames"));
    let every: Option<usize> = flag("--every").map(|s| s.parse().expect("--every N"));
    let images = flag("--images");
    let size = |name: &str, default: usize| std::env::var(name).map_or(default, |v| v.parse().unwrap());
    let (w, h) = (size("FLIGHT_W", 320), size("FLIGHT_H", 180));

    let mut flight = Flight::new();
    let mut window = Mandelbrot::default();
    window.set_resolution(w, h);

    let mut tallies: Vec<Tally> = MAPPINGS.iter().map(|_| Tally::default()).collect();
    // Frame-to-frame change of the whole picture, per mapping: (frames, share
    // of pixels changed by more than 16/255, summed).
    let mut motion = vec![(0usize, 0.0f64); MAPPINGS.len()];
    let mut previous: Option<[Vec<[u8; 4]>; 3]> = None;
    let mut largest: Option<Largest> = None;
    let mut last_budget = window.max_iterations;

    for frame in 0..frames {
        // The flight's frame, then the GUI's.
        let alive = flight.advance(&mut window);
        window.update_perturbation_state();

        let budget = window.max_iterations;
        let sampled = every.is_some_and(|n| frame % n == 0);
        if budget != last_budget || sampled {
            let escapes = window.escape_frame();
            let now = MAPPINGS.map(|mapping| coloured(&window, &escapes, mapping));
            if sampled {
                if let Some(previous) = &previous {
                    for ((now, before), (count, sum)) in now.iter().zip(previous).zip(&mut motion) {
                        let far = now.iter().zip(before).filter(|(p, q)| png::worst_channel(p, q) > 16);
                        *count += 1;
                        *sum += far.count() as f64 / now.len() as f64;
                    }
                }
                previous = Some(now.clone());
            }
            if budget != last_budget {
                // The same view under the budget it had a frame ago. Lower or
                // higher, the reference serves it: a lower budget needs less
                // of the orbit, and a higher one is searched for again.
                let mut before = window.clone();
                before.max_iterations = last_budget;
                before.update_perturbation_state();
                let earlier = before.escape_frame();
                let mut line = format!(
                    "frame {frame:5} zoom {:9.2e} budget {last_budget:>8} → {budget:<8}",
                    window.zoom.x
                );
                for (i, &mapping) in MAPPINGS.iter().enumerate() {
                    let old = coloured(&before, &earlier, mapping);
                    let (mut survivors, mut recoloured, mut far, mut turn) = (0, 0, 0, 0.0);
                    for (p, q) in old.iter().zip(&now[i]) {
                        let escaped = |p: &[u8; 4]| *p != [0, 0, 0, 0xFF];
                        if !(escaped(p) && escaped(q)) {
                            continue;
                        }
                        survivors += 1;
                        if p != q {
                            recoloured += 1;
                            far += (png::worst_channel(p, q) > 16) as usize;
                            turn += (hue(*p) - hue(*q) + 540.0).rem_euclid(360.0) - 180.0;
                        }
                    }
                    let share = recoloured as f64 / survivors.max(1) as f64;
                    let tally = &mut tallies[i];
                    tally.changes += 1;
                    tally.survivors += survivors;
                    tally.recoloured += recoloured;
                    tally.far += far;
                    tally.hue_turn += turn.abs();
                    tally.worst = tally.worst.max(share);
                    line += &format!("  {mapping}: {:5.1}% recoloured", 100.0 * share);
                    if mapping == Mapping::Budget && largest.as_ref().is_none_or(|l| share > l.0) {
                        let after = (window.clone(), escapes.clone());
                        largest = Some((share, [(before.clone(), earlier.clone()), after]));
                    }
                }
                println!("{line}");
            }
            last_budget = budget;
        }
        if !alive {
            break;
        }
    }

    println!("window {w}x{h}, {frames} frames");
    for (mapping, t) in MAPPINGS.iter().zip(&tallies) {
        println!(
            "{mapping}: {} budget changes; of the pixels escaping under both budgets {:.2}% recoloured ({:.2}% by >16/255), worst frame {:.1}%; mean hue turn among them {:.1}°",
            t.changes,
            100.0 * t.recoloured as f64 / t.survivors.max(1) as f64,
            100.0 * t.far as f64 / t.survivors.max(1) as f64,
            100.0 * t.worst,
            t.hue_turn / t.recoloured.max(1) as f64,
        );
    }
    for (mapping, (count, sum)) in MAPPINGS.iter().zip(&motion) {
        if *count > 0 {
            println!(
                "{mapping}: every {} frames, {:.2}% of pixels change by >16/255 from one sample to the next, on average",
                every.unwrap(),
                100.0 * sum / *count as f64
            );
        }
    }
    if let (Some(dir), Some((_, frames))) = (images, largest) {
        std::fs::create_dir_all(&dir).unwrap();
        for mapping in MAPPINGS {
            for (m, escapes) in &frames {
                let path = format!("{dir}/{mapping}_budget_{}.png", m.max_iterations);
                png::save(&path, w, h, coloured(m, escapes, mapping).as_flattened());
                eprintln!("wrote {path}");
            }
        }
    }
}
