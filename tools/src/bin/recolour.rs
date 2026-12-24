use clap::Parser;
use rsfractal_mandelbrot::gamut;
use rsfractal_mandelbrot::mandelbrot::{EscapeFrame, INSIDE, Mandelbrot, Mapping};
use rsfractal_tools::at_least_one;
use rsfractal_tools::colour::linear;
use rsfractal_tools::flight::fly;
use rsfractal_tools::png::{self, Difference};

/// Measures how many pixels each colour mapping recolours when the iteration
/// budget changes during the benchmark flight.
///
/// Only pixels that escape under both the old and the new budget count. Prints a
/// line per change, then per mapping the share recoloured at all and by more than
/// 16/255, and their mean hue turn. The histogram mapping is left out.
#[derive(Parser)]
#[command(verbatim_doc_comment)]
struct Args {
    #[arg(default_value_t = 1500)]
    frames: usize,
    /// Also print how much the picture changes every N frames.
    #[arg(long, value_name = "N", value_parser = at_least_one())]
    every: Option<usize>,
    /// Write the frame that Budget recoloured most, before and after.
    #[arg(long, value_name = "DIR")]
    images: Option<String>,
    /// Window width.
    #[arg(long, env = "FLIGHT_W", value_name = "W", default_value_t = 320)]
    width: usize,
    /// Window height.
    #[arg(long, env = "FLIGHT_H", value_name = "H", default_value_t = 180)]
    height: usize,
}

const MAPPINGS: [Mapping; 3] = [Mapping::Budget, Mapping::Cyclic, Mapping::Linear];

/// Share recoloured, then the view and its escapes under the old and new budgets.
type Largest = (f64, [(Mandelbrot, EscapeFrame); 2]);

fn coloured(m: &Mandelbrot, frame: &EscapeFrame, mapping: Mapping) -> Vec<[u8; 4]> {
    let mut m = m.clone();
    m.mapping = mapping;
    let mut pixels = vec![[0u8; 4]; frame.escape.len()];
    m.colour_escapes(frame, pixels.as_flattened_mut());
    pixels
}

/// Oklch hue, in radians.
fn hue(p: [u8; 4]) -> f64 {
    gamut::oklch(linear(p))[2]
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
    let Args {
        frames,
        every,
        images,
        width: w,
        height: h,
    } = Args::parse();

    let mut tallies: Vec<Tally> = MAPPINGS.iter().map(|_| Tally::default()).collect();
    // Per mapping: samples, and the summed share of pixels off by more than 16/255.
    let mut motion = vec![(0usize, 0.0f64); MAPPINGS.len()];
    let mut previous: Option<[Vec<[u8; 4]>; 3]> = None;
    let mut largest: Option<Largest> = None;
    let mut last_budget = Mandelbrot::default().max_iterations;

    fly(frames, (w, h), |frame, _, window| {
        let budget = window.max_iterations;
        let sampled = every.is_some_and(|n| frame % n == 0);
        if budget != last_budget || sampled {
            let escapes = window.escape_frame();
            let now = MAPPINGS.map(|mapping| coloured(window, &escapes, mapping));
            if sampled {
                if let Some(previous) = &previous {
                    for ((now, before), (count, sum)) in now.iter().zip(previous).zip(&mut motion) {
                        let far = Difference::of(now.as_flattened(), before.as_flattened()).past(16);
                        *count += 1;
                        *sum += far as f64 / now.len() as f64;
                    }
                }
                previous = Some(now.clone());
            }
            if budget != last_budget {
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
                        if *p == INSIDE || *q == INSIDE {
                            continue;
                        }
                        survivors += 1;
                        if p != q {
                            recoloured += 1;
                            far += (png::worst_channel(p, q) > 16) as usize;
                            turn += gamut::hue_turn(hue(*p), hue(*q)).abs();
                        }
                    }
                    let share = recoloured as f64 / survivors.max(1) as f64;
                    let tally = &mut tallies[i];
                    tally.changes += 1;
                    tally.survivors += survivors;
                    tally.recoloured += recoloured;
                    tally.far += far;
                    tally.hue_turn += turn;
                    tally.worst = tally.worst.max(share);
                    line += &format!("  {mapping}: {:5.1}% recoloured", 100.0 * share);
                    let wanted = images.is_some() && mapping == Mapping::Budget;
                    if wanted && largest.as_ref().is_none_or(|l| share > l.0) {
                        let after = (window.clone(), escapes.clone());
                        largest = Some((share, [(before.clone(), earlier.clone()), after]));
                    }
                }
                println!("{line}");
            }
            last_budget = budget;
        }
    });

    println!("window {w}x{h}, {frames} frames");
    for (mapping, t) in MAPPINGS.iter().zip(&tallies) {
        println!(
            "{mapping}: {} budget changes; of the pixels escaping under both budgets {:.2}% recoloured ({:.2}% by >16/255), worst frame {:.1}%; mean hue turn among them {:.1}°",
            t.changes,
            100.0 * t.recoloured as f64 / t.survivors.max(1) as f64,
            100.0 * t.far as f64 / t.survivors.max(1) as f64,
            100.0 * t.worst,
            t.hue_turn.to_degrees() / t.recoloured.max(1) as f64,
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
        for mapping in MAPPINGS {
            for (m, escapes) in &frames {
                let path = format!("{dir}/{mapping}_budget_{}.png", m.max_iterations);
                png::save(&path, w, h, coloured(m, escapes, mapping).as_flattened());
                eprintln!("wrote {path}");
            }
        }
    }
}
